"""All floating activation storages, one SSD service lane, bounded host buffers.

One group per unrolled layer and a separate output group. Writes start at
group boundaries. Backward tensor hooks schedule reads by *logical* depth.
"""

from __future__ import annotations

import ctypes
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

import torch

from ouro.activations import Save, key
from storage.dram_ssd import check_ram, host_memory, timing


class Pool:
    """Allocate and touch the DRAM arena once, outside all timed steps."""

    def __init__(self, book, profile, device):
        self.book, self.device = book, device
        self.gpu = device.type == "cuda"
        self.offsets, self.costs = {}, {}
        self.arena = 0
        for layer, size in book.sizes.items():
            self.offsets[layer] = self.arena
            self.arena += size
            self.costs[layer] = timing(profile, size)
        self.largest = max(book.sizes.values())
        self.required = self.arena + 3 * self.largest

    @contextmanager
    def open(self, shared_worker=None):
        """Use a private arena and stages, optionally sharing a single QD1 lane."""
        check_ram(self.required)
        with host_memory(self.arena) as data:
            self.address = ctypes.addressof(ctypes.c_ubyte.from_buffer(data))
            self.stages = [
                torch.zeros(self.largest, dtype=torch.uint8, device="cpu", pin_memory=self.gpu)
                for _ in range(3)
            ]
            if self.gpu:
                self.d2h = torch.cuda.Stream(device=self.device)
                self.h2d = torch.cuda.Stream(device=self.device)
            # No tensor/accelerator accesses outlive their storage or streams.
            try:
                lane = (
                    nullcontext(shared_worker)
                    if shared_worker is not None
                    else ThreadPoolExecutor(max_workers=1, thread_name_prefix="dram-ssd")
                )
                with lane as worker:
                    self.worker = worker
                    worker.submit(lambda: None).result()
                    yield self
            finally:
                # A borrowed lane outlives this arena, including on exceptional exits.
                if shared_worker is not None:
                    shared_worker.submit(lambda: None).result()
                if self.gpu:
                    torch.cuda.synchronize(self.device)
                self.stages.clear()
                self.address = None


class Session:
    """One training pass. A negative lead forces a fully serialized control."""

    def __init__(self, pool, lead):
        self.pool, self.book = pool, pool.book
        self.lead, self.serial = max(0, lead), lead < 0
        self.group = self.pos = 0
        self.seen, self.pending, self.ready = {}, {}, {}
        self.left = self.book.uses.copy()
        self.cursor = self.book.layers
        self.gpu = pool.gpu
        self.start = time.perf_counter()
        self.events = []
        self.requested, self.needed = {}, {}
        self.write_wait = self.read_wait = 0.0
        self.late = self.on_demand = self.first_reads = 0
        self.bytes_out = self.bytes_in = 0

    def tag(self, name):
        pass

    def constants(self, *args):
        pass

    def now(self):
        return (time.perf_counter() - self.start) * 1000

    def _transfer(self, op, group, stage, fence=None):
        p = self.pool
        if fence is not None:
            fence.synchronize()
        size = self.book.sizes[group]
        memory = p.address + p.offsets[group]
        target = p.costs[group][op]
        dst, src = (memory, stage.data_ptr()) if op == "write" else (stage.data_ptr(), memory)
        begin = self.now()
        ctypes.memmove(dst, src, size)
        copied = self.now()
        remaining = target - (copied - begin)
        if remaining > 0:
            time.sleep(remaining / 1000)
        end = self.now()
        restored = None
        if op == "read":
            if self.gpu:
                with torch.cuda.stream(p.h2d):
                    restored = stage[:size].to(p.device, non_blocking=True)
                    p.h2d.synchronize()  # worker owns this read buffer until DMA completes
            else:
                restored = stage[:size].clone()
            self.bytes_in += size
        else:
            self.bytes_out += size
        self.events.append(
            dict(
                group=group,
                op=op,
                bytes=size,
                start_ms=begin,
                copy_ms=copied - begin,
                target_ms=target,
                service_ms=end - begin,
                ready_ms=self.now(),
                overrun=remaining < 0,
            )
        )
        return restored

    def abort(self):
        # Drain every enqueued transfer even when one failed. Never reuse a
        # staging slot while a preceding CPU copy or DMA still owns it.
        self.pool.worker.submit(lambda: None).result()
        if self.gpu:
            torch.cuda.synchronize(self.pool.device)
        self.ready.clear()

    def _wait_write(self, idx):
        if idx in self.pending:
            t = self.now()
            self.pending[idx].result()
            self.write_wait += self.now() - t

    def _seal(self):
        k = self.group
        if not k:
            return
        fence = self.pool.d2h.record_event() if self.gpu else None
        if self.gpu and self.serial:
            torch.cuda.synchronize(self.pool.device)
        self.pending[k] = self.pool.worker.submit(self._transfer, "write", k, self.stage, fence)
        if self.serial:
            self._wait_write(k)

    def enter(self, idx):
        self._seal()
        self._wait_write(idx - 2)  # release the next staging slot before reuse
        self.group = idx
        self.stage = self.pool.stages[idx % 2]

    def pack(self, t):
        saved = self.book.plan[self.pos]
        self.pos += 1
        if saved is None:
            return t.detach()
        item = self.book.items[saved.slot]
        ident = key(t)
        if saved != Save.capture(t, saved.slot) or item.length != t.untyped_storage().nbytes():
            raise RuntimeError("Saved tensor changed shape, stride or storage")
        if saved.slot in self.seen:
            if self.seen[saved.slot] != ident:
                raise RuntimeError("Unexpected alias change between profiling and offload")
            return saved
        if item.layer != self.group or t.device != self.pool.device:
            raise RuntimeError("Unexpected producer group or device")
        self.seen[saved.slot] = ident
        # Copy the complete backing allocation, even for a transposed or sliced first view.
        raw = t.detach().as_strided((item.length // t.element_size(),), (1,), 0).view(torch.uint8)
        dst = self.stage.narrow(0, item.start, item.length)
        if self.gpu:
            stream = self.pool.d2h
            stream.wait_stream(torch.cuda.current_stream(self.pool.device))
            with torch.cuda.stream(stream):
                dst.copy_(raw, non_blocking=True)
                raw.record_stream(stream)
        else:
            dst.copy_(raw)
        return saved

    def _request(self, group):
        if group in self.ready or self.left[group] <= 0:
            return
        if group not in self.pending:
            raise RuntimeError("Read requested before write submission")
        if self.gpu and self.serial:
            torch.cuda.synchronize(self.pool.device)
        # FIFO service: every write has already been submitted, reads cannot overtake it.
        self.requested[group] = self.now()
        self.ready[group] = self.pool.worker.submit(self._transfer, "read", group, self.pool.stages[2])

    def _advance(self, group):
        if self.lead:
            while self.cursor >= max(1, group - self.lead):
                self._request(self.cursor)
                self.cursor -= 1

    def output(self, t, group):
        if self.lead:
            t.register_hook(lambda grad: self._advance(group))

    def backward(self):
        self._seal()
        if self.pos != len(self.book.plan) or len(self.seen) != len(self.book.items):
            raise RuntimeError("Offload coverage did not match catalog")
        if self.lead:
            # Only one output group. A depth of one starts the last block here.
            self._request(self.book.layers + 1)
            self._advance(self.book.layers + 1)

    def unpack(self, saved):
        if not isinstance(saved, Save):
            return saved
        item = self.book.items[saved.slot]
        group = item.layer
        if self.left[group] == self.book.uses[group]:
            self.needed[group] = self.now()
        if group not in self.ready:
            self.on_demand += 1
            self._request(group)
        future = self.ready[group]
        if self.left[group] == self.book.uses[group]:
            self.first_reads += 1
            self.late += int(not future.done())
        t = self.now()
        block = future.result()
        self.read_wait += self.now() - t
        if self.gpu:
            block.record_stream(torch.cuda.current_stream(self.pool.device))
        self.left[group] -= 1
        if not self.left[group]:
            del self.ready[group]
        return saved.restore(block, item)

    def drain(self):
        for f in (*self.pending.values(), *self.ready.values()):
            f.result()

    def finish(self):
        self.drain()
        if self.bytes_out != self.pool.arena or self.bytes_in != self.pool.arena:
            raise RuntimeError("Incomplete full-activation transfers")
        for record in self.events:
            g = record["group"]
            read = record["op"] == "read"
            record["request_ms"] = self.requested.get(g) if read else None
            record["first_need_ms"] = self.needed.get(g) if read else None
            record["slack_ms"] = (
                self.needed[g] - record["ready_ms"] if read and g in self.needed else None
            )
        self.ready.clear()
        return dict(
            write_B=self.bytes_out,
            read_B=self.bytes_in,
            payload_ssd_write_B=0,
            write_wait_ms=self.write_wait,
            read_wait_ms=self.read_wait,
            late_groups=self.late,
            read_groups=self.first_reads,
            demand_groups=self.on_demand,
            copy_overruns=sum(x["overrun"] for x in self.events),
            service_ms=sum(x["service_ms"] for x in self.events),
        )
