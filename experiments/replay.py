"""Trace-driven QD1 schedule. Disk service may be measured live or modeled."""

from __future__ import annotations

import math
import statistics

from ouro.common import MIB, qtile


def validate(trace):
    if trace.get("schema") != 1:
        raise ValueError("Unsupported trace schema")
    xs, env, link = trace["tensors"], trace["env"], trace["link"]
    n = env["cfg"]["num_hidden_layers"]
    loops = env["args"]["loops"]
    if len(xs) != n * loops or not xs:
        raise ValueError("Incomplete trace")
    if {(x["loop"], x["layer"]) for x in xs} != {
        (r, j) for r in range(1, loops + 1) for j in range(1, n + 1)
    }:
        raise ValueError("Missing/duplicate (loop, layer)")
    if sorted(x["bwd_order"] for x in xs) != list(range(1, len(xs) + 1)):
        raise ValueError("Invalid backward order")
    if sorted(x["logical"] for x in xs) != list(range(1, len(xs) + 1)):
        raise ValueError("Duplicate logical block")
    if any(
        not (0 <= x["fwd_end_ms"] <= x["first_unpack_ms"] < math.inf)
        or x["bytes"] != link["block_B"]
        or x["unpacks"] != 1
        for x in xs
    ):
        raise ValueError("Only dense, same-size, single-use layer inputs are supported")
    if any(not (0 <= link[k] < math.inf) for k in ("d2h_ms", "h2d_ms")):
        raise ValueError("Invalid host calibration")
    if not any(e["event"] == "backward" for e in trace["timeline"]):
        raise ValueError("Missing backward marker")
    return n, loops


def select(trace, policy):
    n, loops = validate(trace)
    # All policies move exactly n blocks. Account for any external aliases separately.
    xs = sorted(trace["tensors"], key=lambda x: x["logical"])
    if policy == "first":
        return xs[:n]
    if policy == "last":
        return xs[-n:]
    if policy == "uniform":
        return xs[::loops]  # 24/4 -> 1,5,9,13,17,21 in each loop
    if policy == "longest":
        picked = sorted(xs, key=lambda x: (-x["reuse_ms"], x["logical"]))[:n]
        return sorted(picked, key=lambda x: x["logical"])
    raise ValueError(policy)


class Service:
    def __init__(self, samples, tail=False):
        fn = (lambda a: qtile(a, 0.99)) if tail else statistics.mean
        self.times = {
            op: fn([x["latency_ms"] for x in samples if x["qd"] == 1 and x["profile"] == op])
            for op in ("write", "read")
        }

    def start(self):
        pass

    def submit(self, op, slot, request_ms):
        return request_ms, request_ms + self.times[op]


def replay(trace, policy, lead, slots, stage_slots, service, mode, run=1, scale=1.0):
    """Fixed single SSD lane, one D2H and one H2D lane. All writes precede reads.

    'slots' limits outstanding prefetched inputs until first use. 'stage_slots'
    limits forward host-staging buffers until disk write completion. Backpressure
    leaves source bytes in HBM and does not stall the forward compute stream.
    """
    if min(slots, stage_slots) < 1 or lead < 0 or not (0 < scale < math.inf):
        raise ValueError("Invalid schedule")
    pick = select(trace, policy)
    first = select(trace, "first")
    inputs = trace["tensors"]
    all_need = [x["first_unpack_ms"] * scale for x in sorted(inputs, key=lambda x: x["bwd_order"])]
    bwd0 = next(x["hi_ms"] * scale for x in trace["timeline"] if x["event"] == "backward")
    block = pick[0]["bytes"]
    d2h, h2d = trace["link"]["d2h_ms"], trace["link"]["h2d_ms"]
    if mode == "p99":
        d2h = trace["link"].get("d2h_p99_ms", d2h)
        h2d = trace["link"].get("h2d_p99_ms", h2d)
    key = dict(
        mode=mode,
        policy=policy,
        lead=lead,
        prefetch_slots=slots,
        staging_slots=stage_slots,
        run=run,
        compute_scale=scale,
    )
    writes, done, waits = [], [], []
    d_avail = h_avail = disk = 0.0
    service.start()
    for k, x in enumerate(sorted(pick, key=lambda v: v["fwd_end_ms"])):
        eligible = x["fwd_end_ms"] * scale
        free = writes[k - stage_slots]["w_end_ms"] if k >= stage_slots else 0.0
        out_start = max(d_avail, eligible, free)
        d_avail = out_start + d2h
        target = max(disk, d_avail)
        start, disk = service.submit("write", k, target)
        writes.append(
            dict(
                **key,
                idx=k,
                logical=x["logical"],
                loop=x["loop"],
                layer=x["layer"],
                bytes=block,
                exclusive=x["exclusive"],
                bwd_order=x["bwd_order"],
                fwd_end_ms=eligible,
                d2h_start_ms=out_start,
                d2h_end_ms=d_avail,
                w_issue_ms=target,
                w_start_ms=start,
                w_end_ms=disk,
                w_ms=disk - start,
            )
        )
    # Each deadline is shifted only by stalls of earlier consumers.
    total = 0.0
    for k, row in enumerate(sorted(writes, key=lambda x: x["bwd_order"])):
        i = row["bwd_order"] - 1
        trigger_idx = i - lead
        trigger = bwd0 if trigger_idx < 0 else all_need[trigger_idx]
        trigger += sum(stall for pos, stall in waits if pos < trigger_idx)
        slot_free = done[k - slots]["consume_ms"] if k >= slots else 0.0
        target = max(trigger, disk, slot_free, row["w_end_ms"])
        start, disk = service.submit("read", row["idx"], target)
        h_start = max(disk, h_avail)
        h_avail = h_start + h2d
        need = all_need[i] + total
        wait = max(0.0, h_avail - need)
        total += wait
        waits.append((i, wait))
        row.update(
            trigger_ms=trigger,
            r_issue_ms=target,
            r_start_ms=start,
            r_end_ms=disk,
            r_ms=disk - start,
            h2d_start_ms=h_start,
            gpu_ready_ms=h_avail,
            base_need_ms=all_need[i],
            shifted_need_ms=need,
            consume_ms=need + wait,
            stall_ms=wait,
            slack_ms=need - h_avail,
        )
        done.append(row)
    # Only count exclusive inputs absent throughout the entire peak interval.
    # Host-staging completion and SSD completion are different events.
    peak = trace["peak_interval"]
    peak_fields = dict(
        peak_event=peak["event"],
        released_at_peak_MiB=None,
        on_ssd_at_peak_MiB=None,
        estimated_peak_GiB=None,
        estimated_reduction_MiB=None,
    )
    if peak["interval_peak_B"] is not None:

        def shifted(t):
            t *= scale
            return t + sum(w for j, w in waits if all_need[j] < t)

        def away(e, field):
            a, b = shifted(e["lo_ms"]), shifted(e["hi_ms"])
            return sum(
                row["bytes"]
                for row in writes
                if row["exclusive"] and row[field] <= a and row["h2d_start_ms"] >= b
            )

        projected = max(e["interval_peak_B"] - away(e, "d2h_end_ms") for e in trace["timeline"])
        peak_fields.update(
            released_at_peak_MiB=away(peak, "d2h_end_ms") / MIB,
            on_ssd_at_peak_MiB=away(peak, "w_end_ms") / MIB,
            estimated_peak_GiB=projected / (1 << 30),
            estimated_reduction_MiB=(peak["interval_peak_B"] - projected) / MIB,
        )
    duration = trace["timeline"][-1]["hi_ms"] * scale
    late = [x["stall_ms"] for x in done]
    summary = dict(
        **key,
        selected=len(done),
        same_as_first=pick == first,
        each_way_MiB=block * len(done) / MIB,
        exclusive_MiB=sum(x["exclusive"] for x in done) * block / MIB,
        **peak_fields,
        missed=sum(x > 0 for x in late),
        stall_sum_ms=total,
        stall_p99_ms=qtile(late, 0.99),
        max_stall_ms=max(late),
        trace_ms=duration,
        extra_pct=100 * total / duration,
        io_service_ms=sum(x["r_ms"] + x["w_ms"] for x in done),
        max_issue_lag_ms=max(
            max(x["r_start_ms"] - x["r_issue_ms"], x["w_start_ms"] - x["w_issue_ms"]) for x in done
        ),
    )
    return summary, done
