"""A bounded SSD probe and a single-lane, rate-limited host-memory store."""

from __future__ import annotations

import ctypes
import json
import math
import mmap
import time
from contextlib import contextmanager
from pathlib import Path

from ouro.common import GIB, MIB, meta, write_csv, write_json
from storage.direct_io import Scratch, benchmark

PROBE_BLOCK = 16 * MIB
PROBE_COUNT = 8
PROBE_WRITE = (2 + PROBE_COUNT * 3 // 2) * PROBE_BLOCK
PROBE_READ = (1 + PROBE_COUNT * 3 // 2) * PROBE_BLOCK
# Prior B200 observation. Throughputs are interpreted as GiB/s. The P99
# request size is an assumption specific to this optional reference profile.
REFERENCE = {"read": (6.8, 39), "write": (4.1, 62), "mixed": (5.24, 59)}


def add_options(p):
    p.add_argument(
        "--backend",
        choices=("dram", "ssd"),
        default="dram",
        help="DRAM with SSD timing (default), or real high-write SSD replay",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--no-probe", action="store_true", help="use B200 reference, no benchmark SSD I/O"
    )
    group.add_argument("--ssd-profile", help="use a saved ssd_profile.json without probing the disk")


def check_options(p, a):
    if a.backend == "ssd" and (a.no_probe or a.ssd_profile):
        p.error("Real SSD mode cannot use --no-probe or --ssd-profile")
    if a.backend == "dram" and a.requests:
        p.error("--requests is only for --backend ssd. DRAM mode has a fixed small probe.")


def reference():
    rows = [
        dict(
            profile=kind,
            op="all" if kind == "mixed" else kind,
            qd=1,
            rep=1,
            count=0,
            bytes=256 * MIB,
            GiB_s=bw,
            p99_ms=tail,
        )
        for kind, (bw, tail) in REFERENCE.items()
    ]
    return dict(
        schema=2,
        source="reference",
        block_B=256 * MIB,
        direct=False,
        summary=rows,
        probe_write_B=0,
        probe_read_B=0,
    )


def probe(folder, out):
    """Two slots, QD1. Exactly 14 writes and 13 reads, including prime()."""
    print("SSD probe only: 16 MiB QD1, 224 MiB writes / 208 MiB reads", flush=True)
    with Scratch(folder, PROBE_BLOCK, 2) as disk:
        raw, rows = benchmark(disk, [1], PROBE_COUNT, 1)
    write_csv(out / "probe_samples.csv", raw)
    write_csv(out / "probe_bandwidth.csv", rows)
    return dict(
        schema=2,
        source="probe",
        block_B=PROBE_BLOCK,
        direct=True,
        **meta(),
        summary=rows,
        probe_write_B=PROBE_WRITE,
        probe_read_B=PROBE_READ,
    )


def timing(profile, block, tail=False):
    """Scale the service budget to the payload. Mixed is diagnostic, not a second link."""
    if profile.get("schema") not in (1, 2) or profile.get("block_B", 0) <= 0:
        raise ValueError("Invalid SSD profile. Use ssd_profile.json or a QD1 calibration.json.")
    if profile["schema"] == 1 and profile["block_B"] != block:
        raise ValueError("Original calibration.json requires a matching block size")
    durations = {}
    for op in ("read", "write"):
        rows = [r for r in profile["summary"] if r["profile"] == op and r["qd"] == 1]
        if not rows:
            raise ValueError(f"Missing QD1 {op} calibration")
        values = []
        for r in rows:
            bw = float(r["GiB_s"])
            p99 = float(r["p99_ms"])
            if not all(math.isfinite(v) and v > 0 for v in (bw, p99)):
                raise ValueError("Invalid profile bandwidth or P99")
            avg = 1000 * block / GIB / bw
            values.append(max(avg, p99 * block / profile["block_B"]) if tail else avg)
        durations[op] = sum(values) / len(values)
    return durations


def prepare_profile(a, out):
    """Called once by the suite, or once for standalone Exp 2. Never retry with real I/O."""
    if a.ssd_profile:
        profile = json.loads(Path(a.ssd_profile).read_text())
    elif a.no_probe:
        profile = reference()
    else:
        profile = probe(a.ssd_dir, out)
    timing(profile, profile["block_B"])
    write_json(out / "ssd_profile.json", profile)
    print(f"SSD timing: {profile['source']} | profile {out / 'ssd_profile.json'}", flush=True)
    return profile


def check_ram(amount):
    """Consider both system memory and the visible container limit."""
    limits = []
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            limits.append(int(line.split()[1]) * 1024)
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            path = root / line[3:].lstrip("/")
            if ".." not in path.parts and path.is_dir():
                root = path
    for parent in (root, *root.parents):
        if not parent.is_relative_to("/sys/fs/cgroup"):
            break
        try:
            maximum = (parent / "memory.max").read_text().strip()
            if maximum != "max":
                limits.append(int(maximum) - int((parent / "memory.current").read_text()))
        except FileNotFoundError:
            pass
    if limits and amount + 256 * MIB > min(limits):
        raise MemoryError(
            f"DRAM store needs {amount / GIB:.2f} GiB plus headroom. "
            "Reduce batch size. No fallback to SSD."
        )


@contextmanager
def host_memory(length):
    """No backing file. If swap is enabled, require a successful lock before touching pages."""
    check_ram(length)
    with mmap.mmap(-1, length, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS) as mem:
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mem))
        if len(Path("/proc/swaps").read_text().strip().splitlines()) > 1:
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(length)) != 0:
                raise MemoryError(
                    "Swap active and DRAM buffer cannot be locked. "
                    "Check memlock limit or use an offline replay. No SSD fallback."
                )
        ctypes.memset(addr, 0, length)
        yield mem


class DramStore:
    """Copy full blocks into anonymous memory, then wait only for remaining service time."""

    def __init__(self, mem, block, slots, times):
        if block < 1 or slots < 1 or len(mem) < block * slots:
            raise ValueError("Invalid DRAM capacity")
        self.mem, self.block, self.slots, self.times = mem, block, slots, times
        self.overruns = 0

    def op(self, mode, slot, buf):
        if len(buf) != self.block or not 0 <= slot < self.slots or mode not in ("read", "write"):
            raise ValueError("Invalid DRAM operation")
        # The worker must let the training thread keep issuing CUDA kernels
        # during a large host copy. ctypes.memmove releases the Python GIL.
        chunk = ctypes.c_ubyte * self.block
        data = chunk.from_buffer(self.mem, slot * self.block)
        stage = chunk.from_buffer(buf)
        dst, src = (data, stage) if mode == "write" else (stage, data)
        finish = time.perf_counter() + self.times[mode] / 1000
        ctypes.memmove(dst, src, self.block)
        left = finish - time.perf_counter()
        if left < 0:
            self.overruns += 1
        elif left > 0.0002:
            time.sleep(left - 0.0001)
        while time.perf_counter() < finish:
            pass


class Estimate:
    """Virtual service used in the fast offline depth sweeps."""

    def __init__(self, times):
        self.times = times

    def start(self):
        pass

    def submit(self, op, slot, request_ms):
        return request_ms, request_ms + self.times[op]
