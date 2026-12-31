#!/usr/bin/env python3
"""Exp 1. Baseline full steps, separate storage lifetime trace and host link calibration."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import statistics as stats
import subprocess
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import ouro_model as om
from common import GIB, MIB, meta, new_folder, qtile, write_csv, write_json
from trace_hooks import Trace


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", help="offline model folder, overrides OURO_MODEL_DIR in .env")
    p.add_argument(
        "--dram-profile",
        help="also measure paired F+B with actual checkpoint transfers using an SSD profile",
    )
    p.add_argument("--out", required=True, help="new output directory")
    p.add_argument("--seq", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--loops", type=int, default=4)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=5, help="timed steps, excluding warmup and trace")
    p.add_argument("--traces", type=int, default=1, help="additional full steps, one trace per step")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--head", choices=("original", "merged"), default="original")
    p.add_argument(
        "--check", action="store_true", help="compare plain/traced loss and sampled gradients"
    )
    p.add_argument("--compare-heads", action="store_true", help="also compare original/merged numerics")
    p.add_argument("--toy", action="store_true", help="tiny random CPU smoke test only")
    p.add_argument("--attention", choices=("flash", "auto"), default="flash")
    a = p.parse_args()
    if a.seq is None:
        a.seq = 16 if a.toy else 1024
    if a.batch is None:
        a.batch = 4 if a.toy else 16
    if min(a.loops, a.batch, a.steps, a.traces, a.warmup) < 1 or a.seq < 2:
        p.error("positive loops, batch, steps, traces and warmup required, seq >= 2")
    return a


def sync(gpu):
    if gpu:
        torch.cuda.synchronize()


def flash(a):
    if a.toy or a.attention == "auto":
        return contextlib.nullcontext()
    return sdpa_kernel(SDPBackend.FLASH_ATTENTION)


def device_check(a, env):
    if a.toy:
        torch.set_num_threads(1)
        env.update(device="CPU synthetic test", dtype="float32", attention="CPU SDPA")
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Check nvidia-smi and your PyTorch build. --toy is CPU-only."
        )
    device = torch.device("cuda", torch.cuda.current_device())
    prop = torch.cuda.get_device_properties(device)
    arch = f"sm_{prop.major}{prop.minor}"
    free, total = torch.cuda.mem_get_info()
    env.update(
        device=prop.name,
        arch=arch,
        dtype="bfloat16",
        torch_archs=torch.cuda.get_arch_list(),
        gpu_total_B=total,
        gpu_free_B=free,
        visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        attention=a.attention,
        allocator=os.getenv("PYTORCH_CUDA_ALLOC_CONF"),
    )
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        env["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id,memory.total", "--format=csv"],
            text=True,
            timeout=5,
        ).strip()
    print(
        f"{prop.name} {arch} | {free / GIB:.2f}/{total / GIB:.2f} GiB free | "
        f"torch {torch.__version__}, CUDA {torch.version.cuda}",
        flush=True,
    )
    if arch not in env["torch_archs"]:
        print(f"Warning: {arch} absent from get_arch_list(). Testing actual kernels.", flush=True)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 support required")
    try:
        with flash(a):
            qkv = [
                torch.randn(1, 2, 128, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
                for _ in range(3)
            ]
            torch.nn.functional.scaled_dot_product_attention(*qkv, is_causal=True).sum().backward()
        sync(True)
    except RuntimeError as e:
        raise RuntimeError(
            "BF16 SDPA fwd/bwd failed. For B200 use a Blackwell-compatible CUDA "
            "wheel and driver. --attention auto is an explicitly different control."
        ) from e
    del qkv
    torch.cuda.empty_cache()
    return device


def calibrate_link(device, n, out):
    """Isolated pinned D2H/H2D at the true per-layer size, no SSD and no training."""
    buf = torch.empty(n, dtype=torch.uint8, pin_memory=True)
    dev = torch.empty(n, dtype=torch.uint8, device=device).random_()
    raw, summary = [], {}
    for d, dst, src in (("d2h", buf, dev), ("h2d", dev, buf)):
        for _ in range(3):
            dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        pairs = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(32)
        ]
        for start, end in pairs:
            start.record()
            end.record()
        torch.cuda.synchronize()
        for start, end in pairs:
            start.record()
            dst.copy_(src, non_blocking=True)
            end.record()
        torch.cuda.synchronize()
        times = [x.elapsed_time(y) for x, y in pairs]
        if min(times) <= 0:
            raise ValueError("Zero-length PCIe timing. Increase input size.")
        raw.extend(dict(direction=d, bytes=n, ms=t, GiB_s=n / GIB * 1000 / t) for t in times)
        summary[d + "_ms"] = stats.median(times)
        summary[d + "_p99_ms"] = qtile(times, 0.99)
        summary[d + "_GiB_s"] = n / GIB * 1000 / stats.median(times)
    write_csv(out / "host_link.csv", raw)
    return dict(block_B=n, **summary)


def check_numeric(a, trainer, ids, out):
    def grad(head, instrument):
        trainer.clear()
        tr = Trace(not a.toy, a.loops * len(trainer.model.model.layers)) if instrument else None
        if tr:
            tr.mark("begin")
        with flash(a):
            with (
                torch.autograd.graph.saved_tensors_hooks(tr.pack, tr.unpack)
                if tr
                else contextlib.nullcontext()
            ):
                loss = trainer.model(ids, a.loops, tr, head)
            if tr:
                tr.mark("forward_end")
            loss.backward()
        v, g = loss.item(), trainer.sample()
        if not math.isfinite(v) or not torch.isfinite(g).all():
            raise ValueError("Nonfinite loss or sampled gradient")
        trainer.clear()
        return v, g

    v0, g0 = grad(a.head, False)
    report = dict(baseline_head=a.head, baseline_loss=v0, grad_samples=g0.numel())
    variants = [("hooks", a.head, True)]
    if a.compare_heads:
        variants.append(("alternative_head", "merged" if a.head == "original" else "original", False))
    for name, head, hook in variants:
        v, g = grad(head, hook)
        err = float(torch.linalg.vector_norm(g - g0) / torch.linalg.vector_norm(g0).clamp_min(1e-12))
        report[name] = dict(head=head, loss=v, abs_loss_error=abs(v - v0), grad_rel_l2=err)
    write_json(out / "numeric.json", report)
    print("Numerics", json.dumps(report), flush=True)
    if report["hooks"]["abs_loss_error"] > 1e-4 or report["hooks"]["grad_rel_l2"] > 0.05:
        raise ValueError("Trace hooks changed sampled numerics. See numeric.json")
    # A merged head is a separate control. We never switch automatically.


def train_step(a, trainer, ids, stage, tr=None):
    gpu = not a.toy
    trainer.clear()
    timers = [torch.cuda.Event(enable_timing=True) for _ in range(4)] if gpu else [None] * 4
    cpu_marks = []
    if gpu:
        for ev in timers:
            ev.record()
        sync(gpu)
        torch.cuda.reset_peak_memory_stats()

    def point(i, name):
        if gpu:
            timers[i].record()
        else:
            cpu_marks.append(time.perf_counter_ns())
        if tr:
            tr.mark(name)
        stage["phase"] = name

    start = time.perf_counter_ns()
    point(0, "forward")
    with flash(a):
        with (
            torch.autograd.graph.saved_tensors_hooks(tr.pack, tr.unpack)
            if tr
            else contextlib.nullcontext()
        ):
            loss = trainer.model(ids, a.loops, tr, a.head)
        point(1, "backward")
        loss.backward()
    point(2, "adamw")
    trainer.update()
    point(3, "end")
    sync(gpu)
    wall = (time.perf_counter_ns() - start) / 1e6
    durations = [
        (timers[i].elapsed_time(timers[i + 1]) if gpu else (cpu_marks[i + 1] - cpu_marks[i]) / 1e6)
        for i in range(3)
    ]
    value = float(loss.detach())
    if not math.isfinite(value):
        raise ValueError("Nonfinite loss")
    if tr:
        peak = max((ev[3] or 0 for ev in tr.events)) if gpu else None
        reserved = max((ev[4] or 0 for ev in tr.events)) if gpu else None
    else:
        peak = torch.cuda.max_memory_allocated() if gpu else None
        reserved = torch.cuda.max_memory_reserved() if gpu else None
    return dict(
        wall_ms=wall,
        fwd_ms=durations[0],
        bwd_ms=durations[1],
        adam_ms=durations[2],
        loss=value,
        tokens_per_s=ids.numel() * 1000 / wall,
        peak_B=peak,
        peak_reserved_B=reserved,
    )


def save_trace(root, tr, env, row, baseline, link):
    root.mkdir()
    rows, timeline = tr.finish()
    peak = max(timeline, key=lambda e: e["interval_peak_B"] or 0)
    groups = []
    for r in range(1, env["args"]["loops"] + 1):
        rr = [x for x in rows if x["loop"] == r]
        gaps = [x["reuse_ms"] for x in rr]
        groups.append(
            dict(
                loop=r,
                blocks=len(rr),
                all_MiB=sum(x["bytes"] for x in rr) / MIB,
                exclusive_MiB=sum(x["bytes"] for x in rr if x["exclusive"]) / MIB,
                min_gap_ms=min(gaps),
                median_gap_ms=stats.median(gaps),
                max_gap_ms=max(gaps),
            )
        )
    trace = dict(
        schema=1,
        env=env,
        step=row,
        baseline_median_ms=baseline,
        timing_ratio=row["wall_ms"] / baseline,
        link=link,
        peak_interval=peak,
        tensors=rows,
        timeline=timeline,
    )
    write_csv(root / "lifetimes.csv", rows)
    write_csv(root / "memory.csv", timeline)
    write_csv(root / "loops.csv", groups)
    write_json(root / "trace.json", trace)
    print(
        f"TRACE {root} | {len(rows)} layer inputs | {rows[0]['bytes'] / MIB:g} MiB/input | "
        f"trace/plain {trace['timing_ratio']:.3f}x",
        flush=True,
    )
    for item in groups:
        print(
            f"  loop {item['loop']} | exclusive {item['exclusive_MiB']:.2f} MiB | "
            f"median gap {item['median_gap_ms']:.3f} ms",
            flush=True,
        )
    if trace["timing_ratio"] > 1.1:
        print("Caution: trace >10% slower than plain step. Use sensitivity runs.", flush=True)


def run(a):
    out = new_folder(a.out)
    env = dict(
        **meta(),
        args=vars(a),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        model="toy" if a.toy else om.MODEL,
        revision=None if a.toy else om.REV,
        sha256=None if a.toy else om.SHA,
    )
    stage = dict(status="started", phase="preflight")
    write_json(out / "status.json", stage)
    logs = []
    try:
        torch.manual_seed(a.seed)
        device = device_check(a, env)
        stage.update(phase="load")
        write_json(out / "environment.json", env)
        model = om.build(a.model_dir, a.toy, device)
        env["cfg"] = {k: model.cfg[k] for k in (*om.KEYS, "rms_norm_eps", "rope_theta")}
        env["parameters"] = sum(p.numel() for p in model.parameters())
        trainer = om.Trainer(model, not a.toy)
        ids = torch.randint(
            1,
            model.cfg["vocab_size"],
            (a.batch, a.seq),
            generator=torch.Generator().manual_seed(a.seed),
        ).to(device)
        size = ids.numel() * model.cfg["hidden_size"] * next(model.parameters()).element_size()
        env["block_B"] = size
        write_json(out / "environment.json", env)
        stage.update(phase="host_link")
        link = (
            dict(block_B=size, d2h_ms=0.0, h2d_ms=0.0, synthetic=True)
            if a.toy
            else calibrate_link(device, size, out)
        )
        write_json(out / "link.json", link)
        if a.check or a.compare_heads:
            stage.update(phase="numeric_check")
            check_numeric(a, trainer, ids, out)
        for role, count in (("warmup", a.warmup), ("baseline", a.steps), ("trace", a.traces)):
            for j in range(count):
                stage.update(role=role, idx=j + 1, phase="setup")
                tr = Trace(not a.toy, a.loops * len(model.model.layers)) if role == "trace" else None
                row = train_step(a, trainer, ids, stage, tr)
                logs.append(dict(role=role, idx=j + 1, **row))
                write_csv(out / "steps.csv", logs)
                peak = f"{row['peak_B'] / GIB:.3f} GiB" if row["peak_B"] is not None else "n/a"
                print(
                    f"{role} {j + 1}: {row['wall_ms']:.2f} ms | loss={row['loss']:.5g} | "
                    f"allocated peak {peak}",
                    flush=True,
                )
                if tr:
                    baseline = stats.median(x["wall_ms"] for x in logs if x["role"] == "baseline")
                    save_trace(out / f"trace_{j:02d}", tr, env, row, baseline, link)
        if a.dram_profile:
            from train_dram import compare

            stage.update(phase="train_dram")
            compare(trainer, ids, a, flash, out)
        timed = [x for x in logs if x["role"] == "baseline"]
        stage.update(
            status="ok",
            baseline_median_ms=baseline,
            tokens_per_s=ids.numel() * 1000 / baseline,
            max_peak_B=None if a.toy else max(x["peak_B"] for x in timed),
        )
        return 0
    except torch.cuda.OutOfMemoryError as exc:
        stage.update(
            status="oom",
            error=str(exc),
            peak_B=torch.cuda.max_memory_allocated(),
            reserved_B=torch.cuda.max_memory_reserved(),
        )
        print("CUDA OOM:", stage["phase"], str(exc)[:350], file=sys.stderr)
        return 42
    except BaseException as exc:
        stage.update(status="failed", error=repr(exc))
        raise
    finally:
        write_json(out / "environment.json", env)
        write_json(out / "status.json", stage)


if __name__ == "__main__":
    sys.exit(run(cli()))
