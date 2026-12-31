"""Two independent runs: activation/recomputation analysis or full activation offload."""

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
        "--exp3",
        action="store_true",
        help="full-activation DRAM offload only, with a resident baseline and prefetch sweep",
    )
    p.add_argument("--seq", type=int)
    p.add_argument("--batch", type=int, help="batch size, or one microbatch size with --pipeline")
    group = p.add_argument_group("Exp 3 · microbatch pipeline")
    group.add_argument(
        "--pipeline", action="store_true", help="compare matched batch sizes and overlaps"
    )
    group.add_argument("--global-batch", type=int, help="examples per accumulation group (8)")
    group.add_argument("--batches", help="microbatch sizes dividing global batch (1,2,4)")
    group.add_argument("--windows", help="in-flight microbatch counts (1,2), always include 1")
    group.add_argument(
        "--lead", type=int, help="fixed layer prefetch depth for all asynchronous arms (2)"
    )
    group.add_argument("--max-host-gib", type=float, help="optional cap on transfer buffers per trial")
    p.add_argument("--loops", type=int, default=4)
    p.add_argument("--head", choices=("original", "merged"), default="original")
    p.add_argument("--attention", choices=("flash", "auto"), default="flash")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--steps", type=int, help="timed steps per policy (3, or 1 in pipeline mode)")
    p.add_argument("--warmup", type=int, help="warmup steps (1, or 0 in pipeline mode)")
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
    p.add_argument("--out", help="new results directory, named after the experiment by default")
    p.add_argument("--toy", action="store_true", help="CPU smoke test, no automatic SSD probe")
    a = p.parse_args(argv)
    a.experiment = "exp3" if a.exp3 else "breakdown"
    if a.pipeline:
        from experiments.pipeline import configure

        configure(a, p)
    elif any(x is not None for x in (a.global_batch, a.batches, a.windows, a.lead, a.max_host_gib)):
        p.error("Pipeline options require --exp3 --pipeline")
    if a.batch is None:
        a.batch = 1
    if a.steps is None:
        a.steps = 1 if a.pipeline else 3
    if a.warmup is None:
        a.warmup = 0 if a.pipeline else 1
    if a.out is None:
        a.out = f"ouro_results_{a.experiment}_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if a.seq is None:
        a.seq = 16 if a.toy else 1024
    if min(a.batch, a.loops, a.steps) < 1 or a.warmup < 0 or a.seq < 2 or not 0 <= a.serve <= 65535:
        p.error("positive batch/steps/loops, seq >= 2, warmup >= 0 and valid port required")
    if not math.isfinite(a.target_pct) or a.target_pct < 0:
        p.error("invalid target percentage")
    if a.breakdown and (a.leads is not None or a.ssd_profile or a.ssd_dir):
        p.error("SSD configuration and prefetch depths are for --exp3 only")
    if a.breakdown:
        a.leads = []
        return a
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
    a.leads = [] if a.pipeline else sorted(set([0, *leads]))
    if not (a.no_probe or a.ssd_profile):
        try:
            a.ssd_dir = ssd_directory(a.ssd_dir)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
    return a


def calibration(a, out, study):
    fresh = not (a.no_probe or a.ssd_profile)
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
        backend="dram",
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
        1,
        model.cfg["vocab_size"],
        (a.global_batch if a.pipeline else a.batch, a.seq),
        generator=torch.Generator().manual_seed(a.seed),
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
    trainer = om.Trainer(model, device.type == "cuda")
    if a.pipeline:
        from experiments.pipeline import execute

        return execute(trainer, ids, a, out, study, calibration(a, out, study))
    runner = Runner(trainer, ids, a)
    steps, events = [], []

    def checkpoint():
        compare(study, a.target_pct)
        write_json(out / "study.json", study)
        # Keep table field names stable across resident and offloaded steps.
        cols = dict.fromkeys(k for step in steps for k in step)
        write_csv(out / "steps.csv", [cols | step for step in steps])
        write_csv(out / "transfers.csv", events)
        for name, items in (
            ("baseline" if a.exp3 else "recompute", list(study["policies"].values())),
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

    if a.breakdown:
        run_breakdown(runner, out, study, run, checkpoint)
    else:
        run_exp3(runner, out, study, run, checkpoint)
    checkpoint()
    study["status"] = (
        "partial"
        if any(x["status"] != "ok" for x in [*study["policies"].values(), *study["sweep"]])
        else "ok"
    )
    if a.exp3:
        print("Measured prefetch decision:", study["decision"], flush=True)
    else:
        print("Activation breakdown complete.", flush=True)


def run_breakdown(runner, out, study, run, checkpoint):
    """Measure the six resident policies. No probe, transfer pool or depth sweep."""
    runner.prime()
    detail = []
    for policy in om.POLICIES:
        cleanup()
        row = study["policies"][policy] = dict(policy=policy, status="profiling")
        try:
            catalog = discover(runner.trainer.model, runner.ids, runner.args, policy)
        except torch.cuda.OutOfMemoryError:
            row.update(status="profile_oom")
            checkpoint()
            continue
        row.update(catalog.summary())
        detail.extend(dict(policy=policy, **item) for item in catalog.details())
        write_csv(out / "activations.csv", detail)
        run(policy, row)
    if not any(r.get("status") == "ok" for r in study["policies"].values()):
        raise RuntimeError("No resident trial fits. Lower --batch or --seq.")


def run_exp3(runner, out, study, run, checkpoint):
    """Get only the layout needed to move tensors, then time full saves throughout."""
    a = runner.args
    profile = calibration(a, out, study)
    full = discover(runner.trainer.model, runner.ids, a, "none")
    pool = Pool(full, profile, runner.ids.device)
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
    row = study["policies"]["none"] = dict(policy="none", status="running", saved_B=full.payload)
    try:
        runner.prime("none")
        study["reference_policy"] = "none"
    except torch.cuda.OutOfMemoryError:
        # Only the untimed reference may need a low-memory path. The actual
        # resident baseline stays missing, never replaced with a proxy time.
        row["status"] = "oom"
    if row["status"] == "oom":
        runner.trainer.clear()
        cleanup()
        print(
            "Resident reference OOM. Using one untimed layer-checkpoint reference for validation only.",
            flush=True,
        )
        runner.prime("layer")
        study["reference_policy"] = "layer"
        checkpoint()
    else:
        run("none", row)
    with pool.open():
        for lead in [-1, *a.leads]:
            trial = dict(lead=lead, status="running")
            study["sweep"].append(trial)
            run("none", trial, pool, lead)
    if not study["decision"]["tested"]:
        raise RuntimeError("No asynchronous trial fits. Lower --batch or --seq.")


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
        experiment=a.experiment,
        status="running",
        exp3=a.exp3,
        toy=a.toy,
        seq=a.seq,
        batch=a.global_batch if a.pipeline else a.batch,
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
        if not a.pipeline:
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
