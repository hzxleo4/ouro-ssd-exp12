"""Exp 3: fixed-work gradient accumulation with bounded, FIFO microbatch overlap."""

from __future__ import annotations

import math
import time
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from statistics import median

import torch

from experiments.measure import Runner, cleanup
from ouro.activations import discover
from ouro.common import GIB, write_csv, write_json
from ouro.runtime import flash, sync
from storage.activations import Pool, Session
from storage.dram_ssd import check_ram


def configure(a, parser):
    if not a.exp3 or a.leads is not None:
        parser.error("Use --exp3 --pipeline with a single --lead (not --leads)")
    if a.batch is not None and a.batches is not None:
        parser.error("Choose --batch or --batches")
    if a.global_batch is None:
        a.global_batch = 8
    if a.global_batch < 1:
        parser.error("--global-batch must be positive")

    def sizes(text, default):
        if text is None:
            return default
        try:
            values = sorted(set(int(v) for v in text.split(",")))
            if min(values) < 1:
                raise ValueError
            return values
        except ValueError:
            parser.error("Use comma-separated positive integers for --batches and --windows")

    defaults = [i for i in (1, 2, 4) if a.global_batch % i == 0]
    a.batches = sizes(a.batches, defaults if a.batch is None else [a.batch])
    if any(b < 1 or a.global_batch % b for b in a.batches):
        parser.error("Every microbatch size must divide --global-batch exactly")
    a.windows = sorted({1, *sizes(a.windows, [2])})
    if a.lead is None:
        a.lead = 2
    if not 0 <= a.lead <= (6 if a.toy else 24) * a.loops:
        parser.error("--lead must be between 0 and the unrolled depth")
    if a.max_host_gib is not None and not (0 < a.max_host_gib < math.inf):
        parser.error("--max-host-gib must be finite and positive")
    a.experiment = "exp3_pipeline"


def schedule(count, window):
    """Fill, alternate the oldest backward with a fresh forward, then drain."""
    if not 1 <= window <= count:
        raise ValueError("Invalid number of in-flight microbatches")
    live = deque()
    for index in range(count):
        yield "F", index
        live.append(index)
        if len(live) == window:
            yield "B", live.popleft()
    while live:
        yield "B", live.popleft()


@contextmanager
def slots(book, profile, device, window, limit_gib=None):
    """Independent arenas on one emulated device. Allocate outside the wall clock."""
    pools = [Pool(book, profile, device) for _ in range(window)]
    required = sum(p.required for p in pools)
    if limit_gib is not None and required > limit_gib * GIB:
        raise MemoryError(f"Buffers need {required / GIB:.3f} GiB, above --max-host-gib")
    check_ram(required)
    with ExitStack() as stack:
        lane = None
        for p in pools:
            stack.enter_context(p.open(shared_worker=lane))
            lane = p.worker
        yield pools


def group(tr, chunks, a, pools=(), lead=0, policy="none"):
    """One gradient accumulation. All chunks share weights and have equal valid-token counts."""
    count, window = len(chunks), len(pools) or 1
    gpu = chunks[0].is_cuda
    if pools and policy != "none":
        raise ValueError("All timed transfers require full saves")
    tr.clear()
    sync(gpu)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    losses, spans, live, completed = [], [], {}, []
    start = time.perf_counter()

    def now():
        return 1000 * (time.perf_counter() - start)

    try:
        with flash(a):
            for phase, i in schedule(count, window):
                begin = now()
                if phase == "F":
                    session = Session(pools[i % window], lead) if pools else None
                    live[i] = (session, None)
                    hooks = nullcontext()
                    if session:
                        session.start = start  # all worker events use this group's time origin
                        hooks = torch.autograd.graph.saved_tensors_hooks(session.pack, session.unpack)
                    with hooks:
                        loss = tr.model(chunks[i], a.loops, head=a.head, policy=policy, watch=session)
                    if session:
                        session.backward()  # flush the last write and issue initial read-ahead
                    losses.append(loss.detach())
                    live[i] = session, loss / count
                    del loss, hooks
                else:
                    session, scaled = live[i]
                    scaled.backward()
                    if session:
                        completed.append((i, session.finish(), session.events))
                    del live[i], scaled
                spans.append(dict(micro=i, phase=phase, start_ms=begin, end_ms=now()))
        sync(gpu)
        elapsed = now()
        peak = torch.cuda.max_memory_allocated() if gpu else None
        sample = float(torch.stack(losses).mean()), tr.sample()
        metrics = dict(wall_ms=elapsed, peak_B=peak, loss=sample[0])
        for _, stats, _ in completed:
            for key, value in stats.items():
                metrics[key] = metrics.get(key, 0) + value
        ops = sorted(
            [dict(micro=i, **op) for i, _, events in completed for op in events],
            key=lambda x: x["start_ms"],
        )
        if ops:
            # The model permits overlapped computation, never parallel SSD service.
            for x, y in zip(ops, ops[1:]):
                if x["start_ms"] + x["service_ms"] > y["start_ms"] + 1e-6:
                    raise RuntimeError("Overlapping transfers on the shared SSD lane")
            if metrics["write_B"] != metrics["read_B"] or metrics["write_B"] != count * pools[0].arena:
                raise RuntimeError("Unequal activation volume across microbatches")
        return metrics, spans, ops, sample
    except BaseException:
        for session, _ in live.values():
            if session:
                session.abort()
        raise
    finally:
        tr.clear()


def validate(metrics, sample, reference):
    value, grad = sample
    expected, ref = reference
    metrics["loss_abs"] = delta = abs(value - expected)
    norm = torch.linalg.vector_norm(ref).clamp_min(1e-12)
    metrics["grad_rel"] = err = float(torch.linalg.vector_norm(grad - ref) / norm)
    if not (math.isfinite(err) and err <= 0.05 and delta <= 1e-4):
        raise RuntimeError(f"Accumulated loss or gradient mismatch: {delta=}, {err=}")


def measure(tr, chunks, a, pools, lead, ref):
    steps, spans, ops = [], [], []
    for step in range(1 - a.warmup, a.steps + 1):
        metrics, phases, transfers, sample = group(tr, chunks, a, pools, lead)
        if ref is None:
            ref = sample
        validate(metrics, sample, ref)
        if step <= 0:
            continue
        steps.append(dict(step=step, **metrics))
        spans.extend(dict(step=step, **x) for x in phases)
        ops.extend(dict(step=step, **x) for x in transfers)
    stats = {}
    for k, v in metrics.items():
        reduce = max if k in {"peak_B", "loss_abs", "grad_rel"} else median
        stats[k] = reduce(r[k] for r in steps) if v is not None else None
    elapsed = stats["wall_ms"]
    mid = min(steps, key=lambda r: abs(r["wall_ms"] - elapsed))
    stats.update(
        tokens_s=a.global_batch * a.seq * 1000 / elapsed,
        ms_per_sample=elapsed / a.global_batch,
        min_ms=min(r["wall_ms"] for r in steps),
        max_ms=max(r["wall_ms"] for r in steps),
        timeline=dict(
            step=mid["step"],
            wall_ms=mid["wall_ms"],
            spans=[
                [x["micro"], x["phase"], x["start_ms"], x["end_ms"]]
                for x in spans
                if x["step"] == mid["step"]
            ],
            ops=[
                [x["micro"], x["op"], x["start_ms"], x["start_ms"] + x["service_ms"]]
                for x in ops
                if x["step"] == mid["step"]
            ],
        ),
    )
    return stats, steps, spans, ops, ref


def compare(rows):
    """Isolate batch size, within-batch asynchronous I/O and cross-batch scheduling."""
    times = {(r["batch"], r["mode"], r["window"]): r["wall_ms"] for r in rows if r["status"] == "ok"}
    first = min((r["batch"] for r in rows), default=None)
    for r in rows:
        if r["status"] != "ok":
            continue
        b, t = r["batch"], r["wall_ms"]
        base = times.get((b, "resident", 1))
        serial = times.get((b, "sync", 1))
        single = times.get((b, "async", 1))
        small = times.get((first, r["mode"], r["window"]))
        r["batch_gain_pct"] = 100 * (small / t - 1) if small else None
        r["overhead_pct"] = 100 * (t / base - 1) if base else None
        r["pipeline_gain_pct"] = 100 * (single / t - 1) if single and r["mode"] == "pipeline" else None
        r["hidden_pct"] = (
            100 * (serial - t) / (serial - base)
            if serial and base and serial > base and r["mode"] != "resident"
            else None
        )
        r["io_floor_x"] = r["target_ms"] / base if base and r.get("target_ms") else None


def execute(tr, ids, a, out, study, profile):
    rows, steps, spans, ops = [], [], [], []
    study.update(
        global_batch=a.global_batch,
        batches=a.batches,
        windows=a.windows,
        lead=a.lead,
        max_host_gib=a.max_host_gib,
        rows=rows,
        lanes=1,
    )

    def save():
        compare(rows)
        write_json(out / "study.json", study)
        for name, items in (
            ("batch_summary", rows),
            ("steps", steps),
            ("schedule", spans),
            ("transfers", ops),
        ):
            keys = dict.fromkeys(k for r in items for k in r if k != "timeline")
            write_csv(out / (name + ".csv"), [{k: r.get(k) for k in keys} for r in items])

    # A single untimed, zero-LR step materializes the optimizer. All measured
    # groups use full saves, fresh gradients and the same input in the same order.
    Runner(tr, ids[:1], a).prime("layer")
    for b in a.batches:
        chunks = ids.split(b)
        n = len(chunks)
        ref, book, reference = None, None, "none"
        arms = [("resident", 1, None), ("sync", 1, -1)]
        arms += [("async" if w == 1 else "pipeline", w, a.lead) for w in a.windows if w <= n]
        for mode, w, lead in arms:
            cleanup()
            label = dict(batch=b, micros=n, mode=mode, window=w, lead=lead)
            row = dict(**label, status="running", host_B=0)
            rows.append(row)
            print(f"Batch {b} × {n} | {mode} W={w}", flush=True)
            try:
                pool_context = nullcontext(())
                if mode != "resident":
                    if ref is None:
                        # Validate against the same chunking. Never report fallback time as resident.
                        ref = group(tr, chunks, a, policy="layer")[-1]
                        cleanup()
                    if book is None:
                        book = discover(tr.model, chunks[0], a, "none")
                        cleanup()
                    pool = Pool(book, profile, ids.device)
                    row.update(
                        host_B=w * pool.required,
                        target_ms=n * sum(sum(v.values()) for v in pool.costs.values()),
                    )
                    print(
                        f"  host buffers {row['host_B'] / GIB:.2f} GiB, SSD floor {row['target_ms']:.1f} ms",
                        flush=True,
                    )
                    pool_context = slots(book, profile, ids.device, w, a.max_host_gib)
                row["reference"] = reference
                with pool_context as pools:
                    stats, raw, phases, transfers, ref = measure(tr, chunks, a, pools, lead, ref)
                row.update(status="ok", **stats)
                for target, results in ((steps, raw), (spans, phases), (ops, transfers)):
                    target.extend(dict(**label, **item) for item in results)
                print(f"  {row['wall_ms']:.2f} ms/group, {row['tokens_s']:.1f} tokens/s", flush=True)
            except torch.cuda.OutOfMemoryError:
                row.update(status="oom")
                if mode == "resident":
                    reference = "layer"
                print("  OOM: skipping this arm.", flush=True)
            except MemoryError as exc:
                row.update(status="host_limit", reason=str(exc))
                print(f"  Skipped: {exc}", flush=True)
            except BaseException:
                row.update(status="failed")
                raise
            finally:
                tr.clear()
                save()
            if row.get("pipeline_gain_pct") is not None:
                print(f"  throughput vs async W=1: {row['pipeline_gain_pct']:+.2f}%", flush=True)
    study["status"] = "ok" if all(r["status"] == "ok" for r in rows) else "partial"
    if not any(r["status"] == "ok" for r in rows):
        raise RuntimeError("No trial fit. Reduce --seq or --batches.")
