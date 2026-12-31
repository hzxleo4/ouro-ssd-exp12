"""Activation breakdown, selective rematerialization and full DRAM offload."""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path

import torch

from experiments.measure import Runner, cleanup, compare
from ouro import model as om
from ouro.activations import discover
from ouro.common import GIB, meta, new_folder, package, sources, write_csv, write_json
from ouro.runtime import device_check
from storage import dram_ssd as dram
from storage.activations import Pool
from storage.direct_io import ssd_directory


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__, prog="python3 run_b200.py")
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--breakdown", action="store_true", help="six matched policies, no SSD benchmark"
    )
    action.add_argument(
        "--exp3", action="store_true", help="breakdown plus all activations to paced DRAM"
    )
    p.add_argument("--seq", type=int)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--loops", type=int, default=4)
    p.add_argument("--head", choices=("original", "merged"), default="original")
    p.add_argument("--attention", choices=("flash", "auto"), default="flash")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--steps", type=int, default=3, help="timed F+B steps per policy")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--leads", help="comma-separated logical layers, always include demand reads")
    p.add_argument("--target-pct", type=float, default=5, help="allowed overhead vs full residency")
    p.add_argument("--model-dir", help="require existing weights at this location")
    p.add_argument("--ssd-dir", help="probe directory, defaults to SSD_DIR in .env")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--ssd-profile", help="reuse a calibration file with no SSD benchmark")
    src.add_argument("--no-probe", action="store_true", help="use B200 reference values with no probe")
    serve = p.add_mutually_exclusive_group()
    serve.add_argument("--serve", type=int, nargs="?", const=8765, default=8765)
    serve.add_argument("--no-serve", action="store_true")
    p.add_argument("--out", default="ouro_results_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    p.add_argument("--toy", action="store_true", help="CPU smoke test, no automatic SSD probe")
    a = p.parse_args(argv)
    if a.seq is None:
        a.seq = 16 if a.toy else 1024
    if min(a.batch, a.loops, a.steps) < 1 or a.warmup < 0 or a.seq < 2 or not 0 <= a.serve <= 65535:
        p.error("positive batch/steps/loops, seq >= 2, warmup >= 0 and valid port required")
    if not math.isfinite(a.target_pct) or a.target_pct < 0:
        p.error("invalid target percentage")
    if a.breakdown and (a.leads is not None or a.ssd_profile or a.ssd_dir):
        p.error("SSD configuration and prefetch depths are for --exp3 only")
    if a.toy and not a.ssd_profile and not a.ssd_dir:
        a.no_probe = True
    depth = a.loops * (6 if a.toy else 24)
    try:
        leads = (
            [int(x) for x in a.leads.split(",")]
            if a.leads is not None
            else [k for k in (1, 2, 4, 8, 16, 24) if k <= depth]
        )
        if min([0, *leads]) < 0 or max([0, *leads]) > depth:
            raise ValueError
    except ValueError:
        p.error(f"Use comma-separated integers from 0 to {depth} for --leads")
    a.leads = sorted(set([0, *leads]))
    if a.exp3 and not (a.no_probe or a.ssd_profile):
        try:
            a.ssd_dir = ssd_directory(a.ssd_dir)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
    return a


def calibration(a, out, study):
    profile = None
    fresh = a.exp3 and not (a.no_probe or a.ssd_profile)
    if a.exp3:
        profile = dram.prepare_profile(a, out)
        study["calibration"] = dict(
            source="file" if a.ssd_profile else profile["source"],
            block_B=profile["block_B"],
            summary=[
                {k: r.get(k) for k in ("profile", "op", "qd", "GiB_s", "p99_ms")}
                for r in profile["summary"]
                if r["qd"] == 1
            ],
        )
    budget = dict(
        backend="dram" if a.exp3 else "resident",
        probe_count=int(fresh),
        probe_read_B=dram.PROBE_READ if fresh else 0,
        probe_write_B=dram.PROBE_WRITE if fresh else 0,
        payload_ssd_write_B=0,
        payload_ssd_read_B=0,
    )
    study["budget"] = budget
    write_json(out / "io_budget.json", budget)
    return profile


def conduct(a, out, study):
    env = dict(**meta(), torch=str(torch.__version__), cuda=torch.version.cuda)
    torch.manual_seed(a.seed)
    device = device_check(a, env)
    model = om.build(a.model_dir, a.toy, device)
    ids = torch.randint(
        1, model.cfg["vocab_size"], (a.batch, a.seq), generator=torch.Generator().manual_seed(a.seed)
    ).to(device)
    study.update(
        device=env["device"],
        dtype=env["dtype"],
        depth=len(model.model.layers),
        attention=env["attention"],
        model="CPU toy" if a.toy else om.MODEL,
    )
    write_json(
        out / "environment.json",
        dict(**env, model=study["model"], cfg={k: model.cfg[k] for k in om.KEYS}),
    )
    runner = Runner(om.Trainer(model, device.type == "cuda"), ids, a)
    runner.prime()
    profile = calibration(a, out, study)
    detail, steps, events = [], [], []

    def checkpoint():
        compare(study, a.target_pct)
        write_json(out / "study.json", study)
        # Keep table field names stable across resident and offloaded steps.
        cols = dict.fromkeys(k for step in steps for k in step)
        write_csv(out / "steps.csv", [cols | step for step in steps])
        write_csv(out / "transfers.csv", events)
        for name, items in (
            ("recompute", list(study["policies"].values())),
            ("prefetch", study["sweep"]),
        ):
            cols = sorted({k for row in items for k, v in row.items() if not isinstance(v, dict)})
            write_csv(out / (name + ".csv"), [{k: row.get(k) for k in cols} for row in items])

    def run(policy, row, pool=None, lead=None):
        name = policy if pool is None else ("sync" if lead == -1 else f"lead {lead}")
        print(f"Measuring {name} ...", flush=True)
        try:
            stats, raw, ops = runner.measure(policy, pool, lead)
            row.update(stats)
            steps.extend(dict(variant=name, **r) for r in raw)
            events.extend(dict(lead=lead, **r) for r in ops)
            if pool:
                # One actual timeline, chosen closest to median wall time, per depth.
                mid = min(raw, key=lambda x: abs(x["wall_ms"] - row["wall_ms"]))
                row["timeline"] = dict(
                    step=mid["step"],
                    wall_ms=mid["wall_ms"],
                    ops=[
                        [x["group"], x["op"], x["start_ms"], x["ready_ms"], x["first_need_ms"]]
                        for x in ops
                        if x["step"] == mid["step"]
                    ],
                )
            peak = f"{row['peak_B'] / GIB:.2f} GiB" if row["peak_B"] is not None else "n/a"
            print(f"  median F+B {row['wall_ms']:.2f} ms, peak {peak}", flush=True)
        except torch.cuda.OutOfMemoryError:
            row.update(status="oom")
            print(f"{name} OOM, recording and continuing.", flush=True)
        except BaseException:
            row.update(status="failed")
            raise
        finally:
            checkpoint()

    full = None
    for policy in om.POLICIES:
        cleanup()
        row = study["policies"][policy] = dict(policy=policy, status="profiling")
        try:
            catalog = discover(model, ids, a, policy)
        except torch.cuda.OutOfMemoryError:
            row.update(status="profile_oom")
            checkpoint()
            continue
        row.update(catalog.summary())
        detail.extend(dict(policy=policy, **item) for item in catalog.details())
        write_csv(out / "activations.csv", detail)
        if policy == "none":
            full = catalog
        run(policy, row)
    if not any(r.get("status") == "ok" for r in study["policies"].values()) and not a.exp3:
        raise RuntimeError("No resident trial fits. Lower --batch or --seq.")
    if a.exp3:
        if full is None:
            raise RuntimeError("Full save discovery OOM. Reduce --batch or --seq.")
        pool = Pool(full, profile, device)
        study["transfer"] = dict(
            arena_B=pool.arena,
            host_B=pool.required,
            groups=len(full.sizes),
            raw_B=full.payload,
            largest_B=pool.largest,
            target_ms=sum(sum(x.values()) for x in pool.costs.values()),
        )
        print(
            f"Exp 3: {pool.arena / GIB:.3f} GiB each direction, {pool.required / GIB:.3f} GiB host buffers, "
            "0 SSD payload writes",
            flush=True,
        )
        checkpoint()
        with pool.open():
            for lead in [-1, *a.leads]:
                row = dict(lead=lead, status="running")
                study["sweep"].append(row)
                run("none", row, pool, lead)
    checkpoint()
    if a.exp3 and not study["decision"]["tested"]:
        raise RuntimeError("No asynchronous trial fits. Lower --batch or --seq.")
    study["status"] = (
        "partial"
        if any(x["status"] != "ok" for x in [*study["policies"].values(), *study["sweep"]])
        else "ok"
    )
    print("Measured prefetch decision:", study["decision"] if a.exp3 else "breakdown only", flush=True)


def main(argv=None):
    a = cli(argv)
    from visualize import generate, serve

    bundle = Path(str(Path(a.out)) + ".zip")
    if bundle.exists():
        raise FileExistsError(bundle)
    out = new_folder(a.out)
    write_json(out / "suite.json", dict(args=vars(a), source_sha256=sources()))
    study = dict(
        schema=1,
        status="running",
        exp3=a.exp3,
        toy=a.toy,
        seq=a.seq,
        batch=a.batch,
        loops=a.loops,
        head=a.head,
        steps=a.steps,
        warmup=a.warmup,
        seed=a.seed,
        policies={},
        sweep=[],
    )
    try:
        conduct(a, out, study)
    except BaseException as exc:
        study.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        compare(study, a.target_pct)
        write_json(out / "study.json", study)
        write_json(out / "suite_status.json", {"status": study["status"]})
        try:
            report = generate(out)
        except Exception as exc:
            if study["status"] != "failed":
                raise
            print("Incomplete report:", exc, file=sys.stderr)
        finally:
            package(out, bundle)
    if not a.no_serve:
        serve(report, a.serve)
