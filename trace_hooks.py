"""Instrument only the saved inputs of non-reentrant per-layer checkpoints."""

from __future__ import annotations

import time
from collections import Counter

import torch
from torch.multiprocessing.reductions import StorageWeakRef


class Trace:
    def __init__(self, gpu, n):
        self.gpu = gpu
        self.n = n
        self.active = None
        self.records = []
        self.events = []
        self.pool = []
        self.storage = {}
        self.others = Counter()
        self.pending = {}
        self.unpacks = []
        if gpu:
            # Eagerly create native events. Only the instrumented step uses this pool.
            self.pool = [torch.cuda.Event(enable_timing=True) for _ in range(4 * n + 32)]
            for ev in self.pool:
                ev.record()
            torch.cuda.synchronize()

    def mark(self, tag):
        if self.gpu:
            stamp = self.pool[len(self.events)]
            stamp.record()
            # One allocator snapshot per boundary avoids repeatedly flattening stats.
            stats = torch.cuda.memory_stats_as_nested_dict()
            alloc = stats["allocated_bytes"]["all"]["current"]
            peak = stats["allocated_bytes"]["all"]["peak"]
            reserved = stats["reserved_bytes"]["all"]["peak"]
            # Attribute peaks to adjacent event intervals, not a fabricated exact timestamp.
            torch.cuda.reset_peak_memory_stats()
        else:
            stamp = time.perf_counter_ns()
            alloc = peak = reserved = None
        self.events.append((stamp, tag, alloc, peak, reserved))
        i = len(self.events) - 1
        for k, ref in list(self.pending.items()):
            if ref.expired():
                self.records[k]["release"] = i
                del self.pending[k]
        return i

    def begin(self, x, loop, layer):
        st = x.untyped_storage()
        k = len(self.records)
        if x.storage_offset() or not x.is_contiguous() or st.nbytes() != x.numel() * x.element_size():
            raise RuntimeError(
                "A checkpoint spans a partial/non-dense storage. Revisit the byte model."
            )
        ref = StorageWeakRef(st)
        if ref in self.storage:
            raise RuntimeError("Two checkpoint inputs share storage. Counting twice would bias replay.")
        self.storage[ref] = k
        self.records.append(
            dict(
                loop=loop,
                layer=layer,
                logical=k + 1,
                ref=ref,
                size=st.nbytes(),
                packed=0,
                release=None,
                reads=[],
                ready=self.mark(f"fwd_begin:{loop}.{layer}"),
            )
        )
        self.active = (k, st.data_ptr())

    def end(self):
        k, _ = self.active
        row = self.records[k]
        row["forward_end"] = self.mark("fwd_end:" + str(k + 1))
        self.active = None
        if row["packed"] != 1:
            raise RuntimeError(f"Expected one saved input for block {k + 1}, got {row['packed']}")

    def pack(self, t):
        # Keep a detached tensor in autograd's own packed object only.
        # The recorder never holds activations or their computation graph.
        if self.active is not None and t.numel():
            k, ptr = self.active
            if (
                t.untyped_storage().data_ptr() == ptr
                and t.untyped_storage().nbytes() == self.records[k]["size"]
            ):
                self.records[k]["packed"] += 1
                return k, t.detach()
        if self.active is None and t.numel():
            self.others[StorageWeakRef(t.untyped_storage())] += 1
        return None, t.detach()

    def unpack(self, packed):
        k, tensor = packed
        if k is not None:
            row = self.records[k]
            event = self.mark("bwd_need:" + str(k + 1))
            if not row["reads"]:
                self.unpacks.append(k)
                self.pending[k] = row["ref"]
            row["reads"].append(event)
        return tensor

    def finish(self):
        if len(self.records) != self.n or len(self.unpacks) != self.n:
            raise RuntimeError(
                f"Incomplete trace: {len(self.records)} packs / {len(self.unpacks)} unpacks"
            )
        first = self.events[0][0]
        ms = [(first.elapsed_time(e[0]) if self.gpu else (e[0] - first) / 1e6) for e in self.events]
        if any(b < a for a, b in zip(ms, ms[1:])):
            raise RuntimeError("CUDA events are out of order. Use a single compute stream.")
        timeline = []
        for i, (_, name, alloc, peak, reserve) in enumerate(self.events):
            timeline.append(
                dict(
                    event=name,
                    lo_ms=ms[max(0, i - 1)],
                    hi_ms=ms[i],
                    allocated_B=alloc,
                    interval_peak_B=peak,
                    interval_reserved_B=reserve,
                )
            )
        order = {k: i for i, k in enumerate(self.unpacks)}
        rows = []
        for k, r in enumerate(self.records):
            en, use = ms[r["forward_end"]], ms[r["reads"][0]]
            if en > use:
                raise RuntimeError("Non-causal trace")
            i = r["release"]
            extra = self.others[r["ref"]]
            # A loop boundary can still be held by the gate / vocabulary head.
            # A checkpoint-only offloader cannot count such bytes as released.
            rows.append(
                dict(
                    logical=k + 1,
                    loop=r["loop"],
                    layer=r["layer"],
                    bytes=r["size"],
                    ready_ms=ms[r["ready"]],
                    fwd_end_ms=en,
                    first_unpack_ms=use,
                    last_unpack_ms=ms[r["reads"][-1]],
                    bwd_order=order[k] + 1,
                    unpacks=len(r["reads"]),
                    reuse_ms=use - en,
                    storage_free_lo_ms=None if i is None else ms[i - 1],
                    storage_free_hi_ms=None if i is None else ms[i],
                    extra_saves=extra,
                    exclusive=(extra == 0 and i is not None),
                )
            )
        return rows, timeline
