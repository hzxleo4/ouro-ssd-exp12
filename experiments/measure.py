"""Matched forward/backward timing, correctness gates and prefetch selection."""

from __future__ import annotations

import contextlib
import gc
import math
import time
from statistics import median

import torch

from ouro.runtime import flash, sync
from storage.activations import Session


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Runner:
    """Hold the model, input and optimizer residency constant across policies."""

    def __init__(self, trainer, ids, args):
        self.trainer, self.ids, self.args = trainer, ids, args
        self.gpu = ids.is_cuda
        self.ref = None

    def prime(self, policy="layer"):
        # Initialize the same AdamW states as Exp 1, without changing model weights.
        tr = self.trainer
        tr.clear()
        with flash(self.args):
            loss = tr.model(self.ids, self.args.loops, head=self.args.head, policy=policy)
            loss.backward()
        self.ref = (float(loss.detach()), tr.sample())
        group = tr.opt.param_groups[0]
        initial = group["lr"]
        group["lr"] = 0.0
        try:
            tr.update()
        finally:
            group["lr"] = initial
            tr.clear()
        sync(self.gpu)

    def step(self, policy, pool=None, lead=None):
        if pool is not None and policy != "none":
            raise ValueError("Exp 3 requires recomputation disabled")
        tr, a = self.trainer, self.args
        tr.clear()
        sync(self.gpu)
        transfer = Session(pool, lead) if pool else None
        hooks = (
            torch.autograd.graph.saved_tensors_hooks(transfer.pack, transfer.unpack)
            if transfer
            else contextlib.nullcontext()
        )
        if self.gpu:
            timers = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            for e in timers:
                e.record()
            sync(True)
            torch.cuda.reset_peak_memory_stats()
        marks = []

        def stamp(i):
            if self.gpu:
                timers[i].record()
            else:
                marks.append(time.perf_counter())

        start = time.perf_counter()
        try:
            stamp(0)
            with flash(a):
                with hooks:
                    loss = tr.model(self.ids, a.loops, head=a.head, policy=policy, watch=transfer)
                stamp(1)
                if transfer:
                    transfer.backward()
                loss.backward()
                stamp(2)
            extra = transfer.finish() if transfer else {}
            sync(self.gpu)
            wall = (time.perf_counter() - start) * 1000
            peak = torch.cuda.max_memory_allocated() if self.gpu else None
            elapsed = [
                timers[i].elapsed_time(timers[i + 1]) if self.gpu else (marks[i + 1] - marks[i]) * 1000
                for i in (0, 1)
            ]
            ref, g0 = self.ref
            g = tr.sample()
            norm = torch.linalg.vector_norm(g0).clamp_min(1e-12)
            err = float(torch.linalg.vector_norm(g - g0) / norm)
            delta = abs(float(loss.detach()) - ref)
            if not (math.isfinite(err) and err <= 0.05 and delta <= 1e-4):
                raise RuntimeError(f"Loss or gradient mismatch: {delta=}, {err=}")
            return dict(
                wall_ms=wall,
                fwd_ms=elapsed[0],
                bwd_ms=elapsed[1],
                peak_B=peak,
                loss_abs=delta,
                grad_rel=err,
                **extra,
            ), (transfer.events if transfer else [])
        except BaseException:
            if transfer:
                transfer.abort()
            raise
        finally:
            tr.clear()

    def measure(self, policy, pool=None, lead=None):
        a = self.args
        cleanup()
        rows, events = [], []
        for i in range(-a.warmup, a.steps):
            x, ops = self.step(policy, pool, lead)
            if i < 0:
                continue
            rows.append(dict(step=i + 1, **x))
            events.extend(dict(step=i + 1, **v) for v in ops)
        stats = {}
        for k, val in x.items():
            reduce = max if k in {"loss_abs", "grad_rel", "peak_B"} else median
            stats[k] = reduce(r[k] for r in rows) if val is not None else None
        stats["min_ms"] = min(r["wall_ms"] for r in rows)
        stats["max_ms"] = max(r["wall_ms"] for r in rows)
        return dict(status="ok", **stats), rows, events


def compare(study, limit):
    """Missing baselines remain unavailable. Never replace an OOM with zero."""
    policies, sweep = study["policies"], study["sweep"]
    base, layer = (policies.get(k, {}) for k in ("none", "layer"))
    t0, tc = base.get("wall_ms"), layer.get("wall_ms")
    serial = next((r.get("wall_ms") for r in sweep if r["lead"] == -1), None)
    demand = next((r.get("wall_ms") for r in sweep if r["lead"] == 0), None)
    for r in [*policies.values(), *sweep]:
        if "saved_B" in base and "saved_B" in r:
            r["saved_delta_B"] = base["saved_B"] - r["saved_B"]
        if r.get("status") != "ok":
            continue
        t = r["wall_ms"]
        r["overhead_pct"] = 100 * (t / t0 - 1) if t0 else None
        if tc:
            r["vs_layer_pct"] = 100 * (t / tc - 1)
        r["peak_delta_B"] = (
            base["peak_B"] - r["peak_B"] if base.get("peak_B") and r.get("peak_B") else None
        )
        if "lead" in r:
            r["exposed_ms"] = t - t0 if t0 else None
            r["prefetch_gain_ms"] = demand - t if demand else None
            r["hidden_pct"] = (
                100 * (serial - t) / (serial - t0) if serial and t0 and serial > t0 else None
            )
    if study.get("experiment") == "breakdown":
        return
    valid = [r for r in sweep if r["lead"] >= 0 and r.get("status") == "ok"]
    best = min(valid, key=lambda r: (r["wall_ms"], r["lead"]), default=None)
    acceptable = [r["lead"] for r in valid if t0 and r["overhead_pct"] <= limit]
    study["decision"] = dict(
        threshold_pct=limit,
        best=best["lead"] if best else None,
        minimum=min(acceptable, default=None),
        baseline_ok=bool(t0),
        tested=len(valid),
    )
