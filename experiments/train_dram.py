"""Optional paired F+B measurement using real first-loop checkpoint contents.

One SSD lane is emulated by a worker. Two write buffers bound host staging,
two read buffers feed the GPU. This does not call any disk test functions.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from ouro.common import write_json
from storage.dram_ssd import DramStore, check_ram, host_memory, timing


def byte_view(tensor):
    """View contiguous CPU staging storage without an intermediate bytes object."""
    length = tensor.numel() * tensor.element_size()
    return memoryview((ctypes.c_ubyte * length).from_address(tensor.data_ptr())).cast("B")


class Transfers:
    def __init__(self, store, pool, shape, dtype, device):
        self.store, self.pool, self.device = store, pool, device
        self.gpu = device.type == "cuda"
        self.n = store.slots
        self.lead = 2
        self.stages = [
            torch.empty(shape, device="cpu", dtype=dtype, pin_memory=self.gpu) for _ in range(4)
        ]
        if self.gpu:
            self.d2h = torch.cuda.Stream(device=device)
            self.h2d = torch.cuda.Stream(device=device)
        self.active = None
        self.writes, self.reads = {}, {}
        self.next_read = self.n - 1
        self.copied = 0
        self.count = 0

    def begin(self, x, loop, layer):
        self.active = (self.count, x.data_ptr())
        self.count += 1

    def end(self):
        if self.active is not None:
            raise RuntimeError("A checkpoint input was not captured")

    def mark(self, _):
        pass

    def _write(self, idx, event, host):
        if event is not None:
            event.synchronize()
        self.store.op("write", idx, byte_view(host))

    def pack(self, t):
        if self.active is None or not t.numel() or t.data_ptr() != self.active[1]:
            return None, t.detach()
        idx = self.active[0]
        self.active = None
        if idx >= self.n:
            return idx, t.detach()
        # Wait before overwriting an in-flight staging slot. The original tensor
        # is not retained by the packed object or the worker.
        if idx >= 2:
            self.writes[idx - 2].result()
        host = self.stages[idx % 2]
        if t.shape != host.shape or t.dtype != host.dtype or not t.is_contiguous():
            raise ValueError("Unexpected checkpoint layout")
        event = None
        if self.gpu:
            self.d2h.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.d2h):
                host.copy_(t.detach(), non_blocking=True)
                t.record_stream(self.d2h)
                event = self.d2h.record_event()
        else:
            host.copy_(t.detach())
        self.writes[idx] = self.pool.submit(self._write, idx, event, host)
        return idx, None

    def _read(self, idx):
        self.writes[idx].result()
        host = self.stages[2 + idx % 2]
        self.store.op("read", idx, byte_view(host))
        if not self.gpu:
            return host.clone()
        with torch.cuda.stream(self.h2d):
            result = host.to(self.device, non_blocking=True)
            # Keep staging slot ownership until the device copy completes.
            self.h2d.synchronize()
        return result

    def unpack(self, packed):
        idx, value = packed
        if idx is None:
            return value
        # Backward visits logical layers in reverse. Submit two layers early,
        # including triggers in the preceding (higher-numbered) loop.
        while self.next_read >= max(0, idx - self.lead):
            k = self.next_read
            self.reads[k] = self.pool.submit(self._read, k)
            self.next_read -= 1
        if value is not None:
            return value
        restored = self.reads.pop(idx).result()
        if self.gpu:
            restored.record_stream(torch.cuda.current_stream(self.device))
        self.copied += 1
        return restored


def compare(trainer, ids, args, flash, out):
    """Same weights and inputs, one plain and one transferred step, no optimizer updates."""
    model = trainer.model
    n = len(model.model.layers)
    dtype = next(model.parameters()).dtype
    shape = (*ids.shape, model.cfg["hidden_size"])
    block = math.prod(shape) * next(model.parameters()).element_size()
    profile = json.loads(Path(args.dram_profile).read_text())
    costs = timing(profile, block)
    check_ram((n + 4) * block)

    def step(transfer=None):
        trainer.clear()
        hooks = (
            torch.autograd.graph.saved_tensors_hooks(transfer.pack, transfer.unpack)
            if transfer
            else contextlib.nullcontext()
        )
        if ids.is_cuda:
            torch.cuda.synchronize(ids.device)
            torch.cuda.reset_peak_memory_stats(ids.device)
        start = time.perf_counter()
        with flash(args):
            with hooks:
                loss = model(ids, args.loops, transfer, args.head)
            loss.backward()
        if ids.is_cuda:
            torch.cuda.synchronize(ids.device)
        elapsed = 1000 * (time.perf_counter() - start)
        peak = torch.cuda.max_memory_allocated(ids.device) if ids.is_cuda else None
        grad = trainer.sample().cpu()
        result = dict(ms=elapsed, peak_B=peak, loss=loss.item())
        trainer.clear()
        return result, grad

    with host_memory(n * block) as mem, ThreadPoolExecutor(max_workers=1) as pool:
        store = DramStore(mem, block, n, costs)
        io = Transfers(store, pool, shape, dtype, ids.device)
        base, g0 = step()
        actual, g1 = step(io)
        if io.copied != n or len(io.writes) != n or io.reads:
            raise RuntimeError("Incomplete checkpoint offload")
        err = float(torch.linalg.vector_norm(g1 - g0) / torch.linalg.vector_norm(g0).clamp_min(1e-12))
        delta = abs(base["loss"] - actual["loss"])
        ok = math.isfinite(err) and err <= 0.05 and delta <= 1e-4
        report = dict(
            backend="dram",
            policy="first",
            lead=2,
            blocks=n,
            each_way_B=n * block,
            payload_ssd_write_B=0,
            copy_overruns=store.overruns,
            service_ms=costs,
            baseline=base,
            transfer=actual,
            loss_abs=delta,
            grad_rel_l2=err,
            verified=ok,
            fb_change_pct=100 * (actual["ms"] / base["ms"] - 1),
            peak_saved_B=base["peak_B"] - actual["peak_B"] if ids.is_cuda else None,
        )
        write_json(out / "train_dram.json", report)
        print("Paired F+B, actual checkpoint DRAM transfers:", json.dumps(report), flush=True)
        if not ok:
            raise ValueError("Check train_dram.json: loss or sampled gradient mismatch")
