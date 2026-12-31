#!/usr/bin/env python3
"""Exp 2. Bounded SSD probe, throttled DRAM replay, and opt-in real SSD testing."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from experiments.replay import Service, replay, select, validate
from ouro.common import GIB, MIB, meta, new_folder, write_csv, write_json
from storage import dram_ssd as dram
from storage.direct_io import (
    Live,
    Scratch,
    benchmark,
    buffer,
    filesystem,
    ssd_directory,
)


def integers(value):
    return list(dict.fromkeys(int(x) for x in value.split(",")))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    dram.add_options(p)
    p.add_argument("--trace", type=Path, help="Exp 1 trace.json (required except --bench-only)")
    p.add_argument("--out", required=True, help="new output directory")
    p.add_argument("--ssd-dir", help="existing local SSD directory, overrides SSD_DIR in .env")
    p.add_argument("--bench-only", action="store_true", help="standalone calibration, no replay")
    p.add_argument("--block-mib", type=int, default=64, help="only used without --trace")
    p.add_argument("--reuse-bench", type=Path, help="previous calibration.json, same block size")
    p.add_argument(
        "--offline",
        action="store_true",
        help="skip physical replay, provide a profile or --no-probe to also skip calibration",
    )
    p.add_argument("--qds", type=integers, default=[1, 4])
    p.add_argument("--requests", type=int, help="per profile, queue depth and repetition")
    p.add_argument("--reps", type=int, default=1, help="calibration repetitions")
    p.add_argument("--live-reps", type=int, default=1)
    p.add_argument("--lead", type=int, default=2, help="live prefetch depth in logical blocks")
    p.add_argument("--leads", type=integers, default=[0, 2, 4, 8, 16, 24, 48, 96], help="offline sweep")
    p.add_argument("--slots", type=int, default=2, help="outstanding prefetch slots")
    p.add_argument("--stage-slots", type=int, default=2, help="forward staging slots")
    p.add_argument(
        "--policies", default="first,uniform,longest,last", help="comma-separated offline policies"
    )
    p.add_argument("--live-policies", default="first,uniform", help="also run first with demand reads")
    p.add_argument("--scale", type=float, default=1.0, help="multiply GPU compute intervals only")
    a = p.parse_args()
    dram.check_options(p, a)
    if a.reuse_bench and (a.no_probe or a.ssd_profile):
        p.error("Use only one calibration source")
    if a.backend == "dram" and (a.reps != 1 or a.qds != [1, 4] or a.block_mib != 64):
        p.error("Custom disk benchmark settings require --backend ssd")
    if a.trace is None and not a.bench_only:
        p.error("--trace required for replay")
    if a.bench_only and a.reuse_bench:
        p.error("cannot reuse calibration in --bench-only mode")
    needs_ssd = (
        not (a.reuse_bench and a.offline)
        if a.backend == "ssd"
        else not (a.reuse_bench or a.ssd_profile or a.no_probe)
    )
    if needs_ssd:
        try:
            a.ssd_dir = ssd_directory(a.ssd_dir)
        except (OSError, ValueError, RuntimeError) as exc:
            p.error(str(exc))
    if not a.qds or min(a.qds) < 1 or 1 not in a.qds or max(a.qds) > 32:
        p.error("--qds must include 1 and be in [1,32]")
    if (
        min(a.leads + [a.lead]) < 0
        or min(a.slots, a.stage_slots, a.live_reps, a.reps, a.block_mib) <= 0
    ):
        p.error("invalid depth, slots, size or repetition count")
    if not 0 < a.scale <= 10:
        p.error("--scale must be in (0,10]")
    if a.requests is not None and (a.requests < 2 * max(a.qds) or a.requests % 2):
        p.error("--requests should be even and at least 2*max(qds)")
    for key in ("policies", "live_policies"):
        values = list(dict.fromkeys(getattr(a, key).split(",")))
        if not set(values) <= {"first", "last", "uniform", "longest"}:
            p.error("unknown policy in --" + key)
        setattr(a, key, values)
    return a


def load(path):
    return json.loads(path.read_text())


def run(a, out):
    trace = load(a.trace) if a.trace else None
    n = validate(trace)[0] if trace else 0
    block = trace["link"]["block_B"] if trace else a.block_mib * MIB
    if trace and trace["env"]["args"]["toy"]:
        print("CPU TOY TRACE: functional test only, not GPU evidence.", flush=True)
    count = a.requests or max(2 * max(a.qds), min(128, 2 * max(1, (1024 * MIB) // block)))
    rw_slots = max(n, count, 2)
    if rw_slots % 2:
        rw_slots += 1
    simulated = a.backend == "dram"
    if not simulated and not a.reuse_bench and max(a.qds) * block > 4 * GIB:
        raise ValueError("Requested >4 GiB of benchmark RAM. Reduce --qds.")
    plans = []
    if not a.offline and not a.bench_only:
        plans = list(dict.fromkeys([("first", 0)] + [(p, a.lead) for p in a.live_policies]))
    info = dict(
        **meta(),
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        block_B=block,
        backend=a.backend,
        requests=None if simulated else count,
        qd_kind="paced memory copy, serial"
        if simulated
        else "threads, each with one blocking O_DIRECT operation",
        synthetic_payload=True,
        replay_qd=1,
        live_plans=plans,
    )
    if trace:
        info.update(
            trace_args=trace["env"]["args"],
            trace_device=trace["env"]["device"],
            trace_baseline_ms=trace["baseline_median_ms"],
            trace_ratio=trace["timing_ratio"],
        )
    if simulated:
        fresh = not (a.no_probe or a.ssd_profile or a.reuse_bench)
        if fresh:
            info["filesystem"] = filesystem(a.ssd_dir)
        profile = load(a.reuse_bench) if a.reuse_bench else dram.prepare_profile(a, out)
        costs = dram.timing(profile, block)
        tail_costs = dram.timing(profile, block, True)
        calibration = profile
        info.update(
            profile_source=profile.get("source", "legacy"),
            profile_block_B=profile["block_B"],
            expected_write_B=dram.PROBE_WRITE if fresh else 0,
            expected_read_B=dram.PROBE_READ if fresh else 0,
            workspace_B=2 * dram.PROBE_BLOCK if fresh else 0,
            dram_workspace_B=(n + 1) * block if plans else 0,
            service_ms=costs,
            stress_service_ms=tail_costs,
        )
        write_json(out / "environment.json", info)
        write_csv(out / "bandwidth.csv", profile["summary"])
        print(
            f"DRAM replay | {block / MIB:g} MiB/block | read {costs['read']:.3f} ms | "
            f"write {costs['write']:.3f} ms | payload SSD writes: 0",
            flush=True,
        )
    else:
        io = not a.reuse_bench or plans
        fs = filesystem(a.ssd_dir) if io else {}
        info["filesystem"] = fs
        # One prefill + pure writes + 50% mixed writes in each calibration round.
        tests = 0 if a.reuse_bench else rw_slots + (count + count // 2) * len(a.qds) * a.reps
        live_writes = n * len(plans) * a.live_reps
        info["expected_write_B"] = (tests + live_writes) * block
        info["workspace_B"] = max(rw_slots if not a.reuse_bench else 0, n if plans else 0) * block
        write_json(out / "environment.json", info)
        if io:
            print("Filesystem:", fs.get("findmnt", fs["mount_dir"]), flush=True)
            print(
                f"O_DIRECT block {block / MIB:g} MiB | temporary {info['workspace_B'] / GIB:.3f} GiB | "
                f"planned host writes {info['expected_write_B'] / GIB:.3f} GiB",
                flush=True,
            )
        if a.reuse_bench:
            calibration = load(a.reuse_bench)
            if calibration["block_B"] != block or calibration["schema"] != 1:
                raise ValueError("Use a calibration with exactly matching block size and schema")
            if plans and (
                calibration["fs_device"] != fs["fs_device"] or calibration["host"] != info["host"]
            ):
                raise ValueError("Mismatched calibration host/filesystem for live replay. Recalibrate.")
            raw = calibration["samples"]
        else:
            with Scratch(a.ssd_dir, block, rw_slots) as disk:
                raw, summary = benchmark(disk, a.qds, count, a.reps)
            write_csv(out / "io_samples.csv", raw)
            write_csv(out / "bandwidth.csv", summary)
            calibration = dict(
                schema=1,
                host=info["host"],
                fs_device=fs["fs_device"],
                block_B=block,
                samples=raw,
                summary=summary,
                direct=True,
            )
    write_json(out / "calibration.json", calibration)
    if a.bench_only:
        return

    summaries, rows = [], []

    def one(policy, lead, service, mode, rep=1):
        s, records = replay(trace, policy, lead, a.slots, a.stage_slots, service, mode, rep, a.scale)
        s.update(
            backend=a.backend,
            profile_source=info.get("profile_source", "direct"),
            payload_ssd_write_B=n * block if mode == "live" else 0,
        )
        if mode == "dram":
            s["copy_overruns"] = service.disk.overruns
        else:
            s["copy_overruns"] = None
        summaries.append(s)
        rows.extend(records)
        if mode in ("live", "dram") or (mode == "mean" and lead in (0, a.lead)):
            print(
                f"{mode:5} {policy:8} lead={lead:2d}  missed={s['missed']:2d}/{n}  "
                f"estimated stall {s['stall_sum_ms']:.3f} ms  "
                f"peak saving estimate {s['estimated_reduction_MiB']} MiB",
                flush=True,
            )

    def save():
        write_csv(out / "replay_summary.csv", summaries)
        write_csv(out / "replay_layers.csv", rows)

    for tail, mode in [(False, "mean"), (True, "p99")]:
        if simulated and profile.get("schema") == 2:
            service = dram.Estimate(tail_costs if tail else costs)
        else:
            service = Service(calibration["samples"], tail)
        for pol in a.policies:
            for lead in dict.fromkeys([0, a.lead, *a.leads]):
                one(pol, lead, service, mode)
    write_json(
        out / "selected.json",
        {
            p: [x["logical"] for x in select(trace, p)]
            for p in dict.fromkeys([*a.policies, *(v[0] for v in plans)])
        },
    )
    save()

    def replay_plans(store, buf):
        live = Live(store, buf)
        for i in range(a.live_reps):
            for pol, lead in plans[i % len(plans) :] + plans[: i % len(plans)]:
                if simulated:
                    store.overruns = 0
                one(pol, lead, live, "dram" if simulated else "live", i + 1)
                if not simulated:
                    os.fdatasync(store.fd)
                save()

    if plans:
        if simulated:
            dram.check_ram((n + 1) * block)
            with dram.host_memory(n * block) as mem, dram.host_memory(block) as buf:
                for start in range(0, block, MIB):
                    length = min(MIB, block - start)
                    buf[start : start + length] = os.urandom(length)
                replay_plans(dram.DramStore(mem, block, n, costs), buf)
        else:
            with Scratch(a.ssd_dir, block, n) as disk, buffer(block) as buf:
                replay_plans(disk, buf)
    print(
        f"Results: {out}/replay_summary.csv. GPU stalls and memory savings are estimates only.",
        flush=True,
    )


def main():
    a = cli()
    out = new_folder(a.out)
    write_json(out / "status.json", dict(status="started"))
    try:
        run(a, out)
    except BaseException as exc:
        write_json(out / "status.json", dict(status="failed", error=repr(exc)))
        if isinstance(exc, OSError):
            print(
                "Check mount, permissions and direct I/O alignment. No buffered fallback.",
                file=sys.stderr,
            )
        raise
    write_json(out / "status.json", dict(status="ok"))


if __name__ == "__main__":
    main()
