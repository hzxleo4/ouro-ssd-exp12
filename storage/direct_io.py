"""Linux filesystem O_DIRECT. No raw device access, no fio/root or page-cache drops."""

from __future__ import annotations

import contextlib
import itertools
import mmap
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ouro.common import GIB, MIB, qtile

NS = 1_000_000
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def ssd_directory(override=None):
    """Resolve --ssd-dir first, then the repository .env. Never guess a disk."""
    value = override
    if value is None and ENV_FILE.is_file():
        from dotenv import dotenv_values

        value = dotenv_values(ENV_FILE, interpolate=False).get("SSD_DIR")
    if not value or not value.strip() or any(c in value for c in "\r\n\0"):
        raise ValueError(
            "Set SSD_DIR in .env with python3 run_b200.py --configure-ssd or pass --ssd-dir."
        )
    path = Path(value).expanduser()
    if override is None:
        path = ENV_FILE.parent / path
    if not path.is_dir():
        raise ValueError(f"SSD directory does not exist or is not a directory: {path}")
    return str(path.resolve(strict=True))


def save_ssd_directory(folder):
    """Save a verified SSD path while preserving existing local settings."""
    from dotenv import set_key

    if not ENV_FILE.exists():
        # A newly created .env also needs a valid default model location.
        set_key(ENV_FILE, "OURO_MODEL_DIR", "./Ouro-1.4B")
    set_key(ENV_FILE, "SSD_DIR", folder)


def filesystem(folder):
    folder = Path(folder).resolve(strict=True)
    if not folder.is_dir():
        raise ValueError("--ssd-dir must point to an existing local directory, never a device")
    info = {
        "mount_dir": str(folder),
        "free_B": shutil.disk_usage(folder).free,
        "fs_device": f"{os.major(folder.stat().st_dev)}:{os.minor(folder.stat().st_dev)}",
    }
    for name, cmd in [
        ("findmnt", ["findmnt", "-T", str(folder), "-no", "SOURCE,FSTYPE,TARGET"]),
        ("lsblk", ["lsblk", "-o", "NAME,TYPE,ROTA,SIZE,MODEL,MOUNTPOINT"]),
    ]:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            info[name] = subprocess.check_output(
                cmd, text=True, timeout=10, stderr=subprocess.DEVNULL
            ).strip()
    fields = info.get("findmnt", "").split()
    if len(fields) >= 2 and fields[1] in {"tmpfs", "ramfs", "devtmpfs"}:
        raise ValueError(f"{fields[1]} is a RAM filesystem. Specify a mounted SSD directory.")
    return info


def buffer(n):
    # Anonymous mmap is page-aligned. Touch and fill memory outside timed regions.
    b = mmap.mmap(-1, n)
    try:
        for pos in range(0, n, MIB):
            b[pos : pos + MIB] = os.urandom(min(MIB, n - pos))
        return b
    except BaseException:
        b.close()
        raise


class Scratch:
    """Open an exclusive regular file and immediately unlink our own pathname."""

    def __init__(self, folder, block, slots):
        self.folder = Path(folder).resolve(strict=True)
        if not self.folder.is_dir():
            raise ValueError("Expected a directory for --ssd-dir")
        if not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"):
            raise RuntimeError("Linux with O_DIRECT and preadv/pwritev is required")
        if block <= 0 or block % 4096 or block > (1 << 30):
            raise ValueError("Direct I/O requires block size divisible by 4096 and <= 1 GiB")
        self.block, self.slots = block, slots
        self.length = block * slots
        self.fd = None

    def __enter__(self):
        if shutil.disk_usage(self.folder).free < self.length + (256 << 20):
            raise OSError(f"Need {self.length / GIB:.2f} GiB temporary space plus a 256 MiB margin")
        try:
            with tempfile.TemporaryDirectory(dir=self.folder, prefix=".ouro-exp2-") as tmp:
                path = Path(tmp) / "direct.bin"
                self.fd = os.open(
                    path,
                    os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_DIRECT | os.O_CLOEXEC | os.O_NOFOLLOW,
                    0o600,
                )
                path.unlink()
            os.ftruncate(self.fd, self.length)
            return self
        except BaseException:
            if self.fd is not None:
                os.close(self.fd)
            raise

    def __exit__(self, *_):
        os.close(self.fd)

    def op(self, mode, slot, buf):
        if len(buf) != self.block or not 0 <= slot < self.slots:
            raise ValueError("Unaligned or out-of-range request")
        offset = self.block * slot
        if mode == "write":
            n = os.pwritev(self.fd, [buf], offset)
        elif mode == "read":
            n = os.preadv(self.fd, [buf], offset)
        else:
            raise ValueError(f"Bad operation {mode}")
        if n != self.block:
            raise IOError(f"short direct {mode}: {n}/{self.block}")

    def prime(self, buf):
        # Do not benchmark reads of unwritten extents.
        for i in range(self.slots):
            buf[:8] = i.to_bytes(8, "little")
            self.op("write", i, buf)
        os.fdatasync(self.fd)
        buf[:8] = b"\xff" * 8
        self.op("read", 0, buf)
        if int.from_bytes(buf[:8], "little") != 0:
            raise IOError("Failed scratch-file readback validation")


def bench_round(disk, bufs, kind, qd, count, rep):
    """qd workers each with at most one blocking direct system call in flight."""
    ids = itertools.count()
    clock = []
    gate = threading.Barrier(qd, action=lambda: clock.append(time.perf_counter_ns()), timeout=30)

    def worker(i):
        buf = bufs[i]
        records = []
        gate.wait()
        while True:
            j = next(ids)
            if j >= count:
                break
            mode = ("read" if j % 2 else "write") if kind == "mixed" else kind
            slot = j % disk.slots  # even slots writes, odd slots reads in mixed rounds
            if mode == "write":
                buf[:8] = j.to_bytes(8, "little")
            start = time.perf_counter_ns()
            disk.op(mode, slot, buf)
            end = time.perf_counter_ns()
            records.append(
                dict(
                    profile=kind,
                    qd=qd,
                    rep=rep,
                    request=j,
                    worker=i,
                    op=mode,
                    slot=slot,
                    bytes=disk.block,
                    start_ms=(start - clock[0]) / NS,
                    end_ms=(end - clock[0]) / NS,
                    latency_ms=(end - start) / NS,
                )
            )
        return records

    with ThreadPoolExecutor(max_workers=qd) as pool:
        logs = sum(pool.map(worker, range(qd)), [])
    if len(logs) != count:
        raise RuntimeError("Partial benchmark run")
    os.fdatasync(disk.fd)  # between profiles, not part of transient activation service time
    logs.sort(key=lambda v: v["request"])
    elapsed = max(x["end_ms"] for x in logs) - min(x["start_ms"] for x in logs)
    stats = []
    for mode in ("all", "read", "write") if kind == "mixed" else (kind,):
        times = [x["latency_ms"] for x in logs if mode == "all" or x["op"] == mode]
        stats.append(
            dict(
                profile=kind,
                op=mode,
                qd=qd,
                rep=rep,
                count=len(times),
                bytes=disk.block,
                duration_ms=elapsed,
                GiB_s=len(times) * disk.block / GIB * 1000 / elapsed,
                mean_ms=sum(times) / len(times),
                p50_ms=qtile(times, 0.5),
                p95_ms=qtile(times, 0.95),
                p99_ms=qtile(times, 0.99),
                max_ms=max(times),
                low_sample=len(times) < 100,
            )
        )
    return logs, stats


def benchmark(disk, qds, count, reps):
    logs, stats = [], []
    with contextlib.ExitStack() as stack:
        bufs = [stack.enter_context(buffer(disk.block)) for _ in range(max(qds))]
        disk.prime(bufs[0])
        for r in range(1, reps + 1):
            for q in qds:
                for kind in ("write", "read", "mixed"):
                    raw, summary = bench_round(disk, bufs, kind, q, count, r)
                    logs.extend(raw)
                    stats.extend(summary)
                    v = summary[0]
                    print(
                        f"{kind:5} qd={q} rep={r} {v['GiB_s']:.3f} GiB/s "
                        f"p99={v['p99_ms']:.3f} ms (n={v['count']})",
                        flush=True,
                    )
    return logs, stats


class Live:
    """Timed, dependency-preserving, QD1 O_DIRECT replay of synthetic activation contents."""

    def __init__(self, disk, buf):
        self.disk, self.buf = disk, buf
        self.samples = {}

    def start(self):
        self.samples.clear()
        self.t0 = time.perf_counter_ns()

    def submit(self, op, slot, request_ms):
        target = self.t0 + int(request_ms * NS)
        remaining = target - time.perf_counter_ns()
        if remaining > 200_000:
            time.sleep((remaining - 100_000) / 1e9)
        while time.perf_counter_ns() < target:
            pass
        if op == "write":
            self.buf[:8] = slot.to_bytes(8, "little")
            self.samples[slot] = (self.buf[:32], self.buf[-32:])
        t0 = time.perf_counter_ns()
        self.disk.op(op, slot, self.buf)
        t1 = time.perf_counter_ns()
        if op == "read" and (self.buf[:32], self.buf[-32:]) != self.samples[slot]:
            raise IOError(f"Replay readback sample mismatch for slot {slot}")
        return (t0 - self.t0) / NS, (t1 - self.t0) / NS
