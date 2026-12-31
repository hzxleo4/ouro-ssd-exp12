#!/usr/bin/env python3
"""Run the experiment suite in isolated processes and bundle just the results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import dram_ssd as dram
from common import GIB, MIB, new_folder, write_csv, write_json
from direct_io import Scratch, buffer, filesystem, save_ssd_directory, ssd_directory

HERE = Path(__file__).resolve().parent


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    dram.add_options(p)
    p.add_argument(
        "--train-dram",
        action="store_true",
        help="also compare actual first-loop checkpoint transfers with matched forward/backward steps",
    )
    p.add_argument("--ssd-dir", help="existing local SSD directory, overrides SSD_DIR in .env")
    p.add_argument("--model-dir", help="offline model folder, overrides OURO_MODEL_DIR in .env")
    p.add_argument("--out", default="ouro_results_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    report = p.add_mutually_exclusive_group()
    report.add_argument(
        "--serve",
        type=int,
        nargs="?",
        const=8765,
        help="Serve the finished report on localhost (default 8765)",
    )
    report.add_argument("--no-serve", action="store_true", help="save HTML and ZIP without serving")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--configure-ssd", action="store_true", help="test and save SSD_DIR, then exit")
    mode.add_argument("--full", action="store_true", help="4 cases, 3 runs, 20 steps, serve on 8765")
    mode.add_argument("--quick", action="store_true", help="1Kx4 validation, then 1Kx16 only")
    mode.add_argument(
        "--toy", action="store_true", help="CPU functional smoke test with small direct I/O"
    )
    p.add_argument("--steps", type=int, help="timed steps (5, or 20 with --full)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--runs", type=int, help="independent repetitions (1, or 3 with --full)")
    p.add_argument("--stress-batch", type=int, default=64, help="0 skips the additional 1K stress test")
    p.add_argument("--attention", choices=["flash", "auto"], default="flash")
    p.add_argument("--head", choices=["original", "merged"], default="original")
    p.add_argument("--requests", type=int, help="even direct requests per benchmark case, >=8")
    a = p.parse_args(argv)
    dram.check_options(p, a)
    if a.configure_ssd and (a.no_probe or a.ssd_profile or a.train_dram):
        p.error("Configure the SSD separately from replay options.")
    if a.train_dram and a.backend != "dram":
        p.error("--train-dram requires the DRAM backend")
    if a.steps is None:
        a.steps = 20 if a.full else 5
    if a.runs is None:
        a.runs = 3 if a.full else 1
    if a.full and a.serve is None and not a.no_serve:
        a.serve = 8765
    if a.serve is not None and not 0 <= a.serve <= 65535:
        p.error("Invalid report port")
    if min(a.steps, a.warmup, a.runs) < 1 or a.stress_batch < 0:
        p.error("Invalid steps, warmup, runs or stress batch")
    if a.requests is not None and (a.requests < 8 or a.requests % 2):
        p.error("Use an even --requests >= 8")
    try:
        if a.configure_ssd and a.ssd_dir is None:
            a.ssd_dir = input("本地 SSD 上已有的可写目录 > ").strip()
        if not (a.ssd_profile or a.no_probe):
            a.ssd_dir = ssd_directory(a.ssd_dir)
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        p.error(str(exc) or "Pass --ssd-dir to configure without a terminal.")
    return a


def check_ssd(a):
    if a.no_probe or a.ssd_profile:
        print("No SSD probe or payload I/O. Model files and result logs are separate.", flush=True)
        return {}
    fs = filesystem(a.ssd_dir)
    print("SSD directory:", fs["mount_dir"], flush=True)
    print("SSD mount:", fs.get("findmnt", "unknown"), flush=True)
    print(f"Free space: {fs['free_B'] / GIB:.2f} GiB", flush=True)
    if a.full and a.backend == "ssd":
        # 24 layer inputs at BF16 width 2048. Default calibration uses up to 2 GiB.
        largest_block = max(16, a.stress_batch) * 4 * MIB
        workspace = largest_block * max(24, a.requests or 0)
        if a.requests is None:
            workspace = max(workspace, 2 * GIB)
        if fs["free_B"] < workspace + 256 * MIB:
            raise OSError(f"Need {workspace / GIB:.2f} GiB temporary space plus a 256 MiB margin")
    if a.configure_ssd or (a.full and a.backend == "ssd"):
        with Scratch(fs["mount_dir"], MIB, 2) as disk, buffer(MIB) as buf:
            disk.prime(buf)
        print("O_DIRECT SSD test passed!", flush=True)
    return fs


def launch(script, flags, log, allow_oom=False):
    cmd = [sys.executable, "-u", str(HERE / script)] + [str(v) for v in flags]
    print("+", shlex.join(cmd), flush=True)
    with log.open("w") as f:
        f.write(shlex.join(cmd) + "\n")
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            try:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    f.write(line)
                    f.flush()
            except BaseException:
                proc.terminate()
                raise
    if proc.returncode == 42 and allow_oom:
        return False
    if proc.returncode:
        raise RuntimeError(f"{script} exited {proc.returncode}. See {log}")
    return True


def package(out, bundle):
    # Only outputs generated under this new results directory. No weights or tensor contents.
    with zipfile.ZipFile(bundle, mode="x", compression=zipfile.ZIP_DEFLATED) as z:
        for entry in sorted(out.rglob("*")):
            if (
                entry.is_file()
                and not entry.is_symlink()
                and (entry.suffix in {".csv", ".json", ".log"} or entry == out / "report.html")
            ):
                z.write(entry, arcname=str(entry.relative_to(out.parent)))
    print(f"Result archive: {bundle.resolve()}", flush=True)


def main():
    a = cli()
    try:
        fs = check_ssd(a)
        if a.configure_ssd:
            save_ssd_directory(fs["mount_dir"])
            print("Saved SSD_DIR in .env. Run: python3 run_b200.py --full", flush=True)
            return
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"SSD check failed: {exc}") from exc
    bundle = Path(str(Path(a.out)) + ".zip")
    if bundle.exists():
        raise FileExistsError(bundle)
    out = new_folder(a.out)
    write_json(
        out / "suite.json",
        dict(
            args=vars(a),
            filesystem=fs,
            source_sha256={
                f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.glob("*.py")
            },
        ),
    )
    cases = [(1024, 4, "check"), (1024, 16, "main")]
    if a.toy:
        cases = [(16, 4, "toy")]
    elif not a.quick:
        cases.append((16384, 1, "long"))
        if a.stress_batch:
            cases.append((1024, a.stress_batch, "stress"))
    aggregate, status, ok_replays = [], [], 0
    try:
        if a.backend == "dram":
            dram.prepare_profile(a, out)
            fresh = not (a.ssd_profile or a.no_probe)
            write_json(
                out / "io_budget.json",
                dict(
                    backend="dram",
                    probe_count=int(fresh),
                    probe_write_B=dram.PROBE_WRITE if fresh else 0,
                    probe_read_B=dram.PROBE_READ if fresh else 0,
                    payload_ssd_write_B=0,
                    payload_ssd_read_B=0,
                ),
            )
        for run in range(1, a.runs + 1):
            calibration = {}
            for seq, batch, label in cases:
                name = f"r{run:02d}_{label}_s{seq}_b{batch}"
                one, two = out / (name + "_exp1"), out / (name + "_exp2")
                extra = ["--model-dir", a.model_dir] if a.model_dir else []
                if label in ("check", "toy"):
                    extra += ["--check", "--compare-heads"]
                if a.toy:
                    extra += ["--toy"]
                if a.train_dram and label != "check":
                    extra += ["--dram-profile", out / "ssd_profile.json"]
                args = [
                    "--out",
                    one,
                    "--seq",
                    seq,
                    "--batch",
                    batch,
                    "--loops",
                    4,
                    "--warmup",
                    1 if a.toy else a.warmup,
                    "--steps",
                    2 if a.toy else a.steps,
                    "--attention",
                    a.attention,
                    "--head",
                    a.head,
                    *extra,
                ]
                passed = launch("exp1_trace.py", args, out / (name + "_exp1.log"), True)
                result = json.loads((one / "status.json").read_text())
                status.append(
                    dict(
                        case=name,
                        status=result["status"],
                        phase=result["phase"],
                        median_ms=result.get("baseline_median_ms"),
                        tokens_s=result.get("tokens_per_s"),
                        peak_B=result.get("max_peak_B"),
                    )
                )
                write_csv(out / "baseline.csv", status)
                if not passed:
                    print("OOM recorded; incomplete trace will not be replayed.", flush=True)
                    if label in ("check", "toy"):
                        raise RuntimeError("Validation OOM. Inspect the GPU occupancy and status.json.")
                    continue
                if label == "check":
                    continue
                trace = one / "trace_00" / "trace.json"
                block = json.loads((one / "link.json").read_text())["block_B"]
                args = ["--backend", a.backend, "--trace", trace, "--out", two]
                if a.backend == "dram":
                    args += ["--ssd-profile", out / "ssd_profile.json"]
                else:
                    args += ["--ssd-dir", fs["mount_dir"]]
                if a.requests:
                    args += ["--requests", a.requests]
                elif a.toy and a.backend == "ssd":
                    args += ["--requests", 12]
                if a.backend == "ssd" and block in calibration:
                    args += ["--reuse-bench", calibration[block]]
                launch("exp2_ssd.py", args, out / (name + "_exp2.log"))
                calibration[block] = two / "calibration.json"
                with (two / "replay_summary.csv").open() as f:
                    aggregate.extend(dict(case=name, **row) for row in csv.DictReader(f))
                write_csv(out / "comparison.csv", aggregate)
                ok_replays += 1
        if not ok_replays:
            raise RuntimeError(
                "No replayable configuration completed. Inspect baseline.csv and lower batch."
            )
        ooms = sum(x["status"] == "oom" for x in status)
        write_json(
            out / "suite_status.json",
            dict(status="ok" if not ooms else "partial_oom", replays=ok_replays, ooms=ooms),
        )
        print(f"Completed {ok_replays} cases with replay, {ooms} OOM cases.", flush=True)
    except BaseException as exc:
        write_json(out / "suite_status.json", dict(status="failed", error=repr(exc)))
        raise
    finally:
        # Preserve the measurements even if a partial run cannot be visualized.
        report = None
        try:
            from visualize import generate, serve

            report = generate(out)
        except Exception as exc:
            print(
                f"Report not generated: {exc}. Retry with python visualize.py {shlex.quote(str(out))}",
                file=sys.stderr,
            )
        package(out, bundle)
    if a.serve is not None and report is not None:
        serve(report, a.serve)


if __name__ == "__main__":
    main()
