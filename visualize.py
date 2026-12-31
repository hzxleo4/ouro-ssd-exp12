#!/usr/bin/env python3
"""Generate the offline Ouro experiment report from a result directory or ZIP."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import statistics as st
import tempfile
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath

TEMPLATE = Path(__file__).parent / "reports" / "checkpoints.html"
STUDY_TEMPLATE = TEMPLATE.with_name("activations.html")
PIPELINE_TEMPLATE = TEMPLATE.with_name("pipeline.html")
LIMIT = 64 * 1024 * 1024
PAIR = re.compile(r"^(r(\d+)_(.+)_s(\d+)_b(\d+))_exp[12]$")
FIELDS = (
    "logical loop layer exclusive w_start_ms w_end_ms r_start_ms r_end_ms "
    "h2d_start_ms gpu_ready_ms shifted_need_ms stall_ms slack_ms"
).split()


def clean(v):
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, list):
        return [clean(x) for x in v]
    return v


def value(s):
    if not s:
        return None
    if s in ("True", "False"):
        return s == "True"
    try:
        return clean(float(s))
    except ValueError:
        return s


class Reader:
    """Read known results in place. ZIP contents are never extracted."""

    def __init__(self, path):
        self.path = Path(path)
        self.zip = None
        self.notes = []
        if self.path.is_dir():
            names = [
                f.relative_to(self.path).as_posix()
                for f in self.path.rglob("*")
                if f.suffix in (".csv", ".json") and not f.is_symlink() and f.is_file()
            ]
        elif zipfile.is_zipfile(self.path):
            self.zip = zipfile.ZipFile(self.path)
            names = [
                n
                for n in self.zip.namelist()
                if n.endswith((".csv", ".json"))
                and not n.startswith("/")
                and ".." not in PurePosixPath(n).parts
            ]
        else:
            raise ValueError("Expected a result folder or a ZIP file")
        # Runner ZIPs add one top-level directory. Detect nested suites first.
        roots = {str(PurePosixPath(n).parent) for n in names if PurePosixPath(n).name == "suite.json"}
        if len(roots) > 1:
            self.close()
            raise ValueError("Multiple suites found. Choose one result directory.")
        root = next(iter(roots), ".")
        if not roots and self.zip and names and all("/" in n for n in names):
            first = {n.split("/", 1)[0] for n in names}
            if len(first) == 1 and not PAIR.match(next(iter(first))):
                root = next(iter(first))
        prefix = "" if root == "." else root + "/"
        self.names = {n[len(prefix) :]: n for n in names if n.startswith(prefix)}

    def close(self):
        if self.zip:
            self.zip.close()

    def read(self, name):
        if name not in self.names:
            return "" if name.endswith(".json") else []
        source = self.names[name]
        try:
            if self.zip:
                if self.zip.getinfo(source).file_size > LIMIT:
                    raise ValueError("too large")
                b = self.zip.read(source)
            else:
                f = self.path / source
                if f.stat().st_size > LIMIT:
                    raise ValueError("too large")
                b = f.read_bytes()
            data = b.decode("utf-8-sig")
            if name.endswith(".json"):
                return json.loads(data)
            return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(io.StringIO(data))]
        except (OSError, ValueError, KeyError, csv.Error, zipfile.BadZipFile) as exc:
            self.notes.append(f"{PurePosixPath(name).name} 读取失败 · {type(exc).__name__}")
            return {} if name.endswith(".json") else []

    def obj(self, name):
        v = self.read(name)
        return v if isinstance(v, dict) else {}


def key(row):
    return tuple(
        row.get(k)
        for k in ("mode", "policy", "lead", "run", "prefetch_slots", "staging_slots", "compute_scale")
    )


def one(src, name, exp1, exp2, tr, base, comparison):
    f = lambda n: src.obj(exp1 + n) if exp1 is not None else {}
    g = lambda n: src.obj(exp2 + n) if exp2 is not None else {}
    rows = lambda root, n: src.read(root + n) if root is not None else []
    trace = src.obj(tr + "trace.json") if tr is not None else {}
    hw = trace.get("env") or f("environment.json")
    ssd = g("environment.json")
    args = ssd.get("trace_args") or hw.get("args") or {}
    run = PAIR.match(name + "_exp1")
    state = f("status.json")
    stage2 = g("status.json")
    stat = (
        state.get("status")
        or base.get("status")
        or stage2.get("status")
        or ("ok" if trace else "unknown")
    )
    steps = [x for x in rows(exp1, "steps.csv") if x.get("role") == "baseline"]
    wall = [x["wall_ms"] for x in steps if isinstance(x.get("wall_ms"), (float, int))]
    ms = (
        state.get("baseline_median_ms")
        or base.get("median_ms")
        or (
            st.median(wall) if wall else trace.get("baseline_median_ms") or ssd.get("trace_baseline_ms")
        )
    )
    bw = rows(exp2, "bandwidth.csv")
    reused = bool(ssd.get("args", {}).get("reuse_bench"))
    if not bw:
        bw = g("calibration.json").get("summary", [])
    summary = rows(exp2, "replay_summary.csv") or comparison
    indices = {key(r): i for i, r in enumerate(summary)}
    layers = [[] for _ in summary]
    for item in rows(exp2, "replay_layers.csv"):
        k = indices.get(key(item))
        if k is not None:
            layers[k].append([item.get(x) for x in FIELDS])
    footprint = trace.get("tensors") or rows(tr, "lifetimes.csv")
    timeline = trace.get("timeline") or rows(tr, "memory.csv")
    num = f("numeric.json")
    size = hw.get("block_B") or ssd.get("block_B") or (bw[0].get("bytes") if bw else None)
    return dict(
        name=name,
        run=int(run[2]) if run else (int(name[6:]) + 1 if name.startswith("trace_") else 1),
        kind=run[3] if run else "single",
        seq=args.get("seq") or (int(run[4]) if run else None),
        batch=args.get("batch") or (int(run[5]) if run else None),
        loops=args.get("loops"),
        toy=bool(args.get("toy")),
        head=args.get("head"),
        device=hw.get("device") or ssd.get("trace_device"),
        dtype=hw.get("dtype"),
        model=hw.get("model"),
        gpu=hw.get("gpu_total_B"),
        block=size,
        status=stat,
        phase=state.get("phase") or base.get("phase"),
        ioStatus=stage2.get("status") if stage2 != state else None,
        ms=ms,
        tps=state.get("tokens_per_s")
        or base.get("tokens_s")
        or (
            args["seq"] * args["batch"] * 1000 / ms
            if ms and args.get("seq") and args.get("batch")
            else None
        ),
        peak=state.get("max_peak_B") or base.get("peak_B"),
        ratio=trace.get("timing_ratio") or ssd.get("trace_ratio"),
        steps=steps,
        hooks=num.get("hooks"),
        link=trace.get("link") or f("link.json"),
        peakEvent=trace.get("peak_interval"),
        tensors=footprint,
        timeline=timeline,
        bandwidth=bw,
        backend=ssd.get("backend"),
        profileBlock=ssd.get("profile_block_B"),
        profileSource=ssd.get("profile_source"),
        costs=ssd.get("service_ms"),
        budget=src.obj("io_budget.json") or dict(probe_write_B=ssd.get("expected_write_B")),
        training=f("train_dram.json"),
        reused=reused,
        summary=summary,
        layers=layers,
    )


def collect(path):
    src = Reader(path)
    try:
        if "study.json" in src.names:
            study = src.obj("study.json")
            if study.get("schema") != 1:
                raise ValueError("Unknown study schema")
            return clean({"study": study})
        base = {x["case"]: x for x in src.read("baseline.csv") if x.get("case")}
        cmp = {}
        for x in src.read("comparison.csv"):
            cmp.setdefault(x.get("case"), []).append(x)
        cases = []
        keys = set(base) | {k for k in cmp if k}
        for rel in src.names:
            m = PAIR.match(rel.split("/", 1)[0])
            if m:
                keys.add(m[1])
        for k in sorted(keys):
            cases.append(
                one(
                    src,
                    k,
                    k + "_exp1/",
                    k + "_exp2/",
                    k + "_exp1/trace_00/",
                    base.get(k, {}),
                    cmp.get(k, []),
                )
            )
        if not cases:
            ids = sorted(
                {
                    n.rsplit("/", 1)[0] + "/"
                    for n in src.names
                    if re.fullmatch(r"trace_\d+/(?:trace.json|lifetimes.csv)", n)
                }
            )
            if ids:
                cases = [one(src, s.rstrip("/"), "", None, s, {}, []) for s in ids]
            elif set(src.names).intersection(
                {
                    "trace.json",
                    "lifetimes.csv",
                    "steps.csv",
                    "bandwidth.csv",
                    "replay_summary.csv",
                    "calibration.json",
                    "status.json",
                }
            ):
                cases = [one(src, "standalone", "", "", "", {}, [])]
        if not cases:
            raise ValueError("No Ouro Exp 1 or Exp 2 results in the selected input.")
        return clean(
            dict(
                cases=cases,
                notes=src.notes,
                fields=FIELDS,
                state=src.obj("suite_status.json").get("status"),
            )
        )
    finally:
        src.close()


def generate(source, output=None):
    source = Path(source)
    path = (
        Path(output)
        if output
        else (source / "report.html" if source.is_dir() else source.with_suffix(".html"))
    )
    if path.suffix.lower() != ".html" or path.resolve() in (
        source.resolve(),
        TEMPLATE.resolve(),
        STUDY_TEMPLATE.resolve(),
        PIPELINE_TEMPLATE.resolve(),
    ):
        raise ValueError("Choose a separate .html output path")
    data = collect(source)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template_file = STUDY_TEMPLATE if "study" in data else TEMPLATE
    if data.get("study", {}).get("experiment") == "exp3_pipeline":
        template_file = PIPELINE_TEMPLATE
    template = template_file.read_text(encoding="utf-8")
    if template.count("<!--OURO_DATA-->") != 1:
        raise ValueError("Report template is incomplete")
    page = template.replace("<!--OURO_DATA-->", payload)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(page)
        os.replace(tmp, path)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
    print("Offline report:", path.resolve(), flush=True)
    return path


def serve(path, port):
    """Expose only the selected HTML on the server's loopback interface."""
    body = Path(path).read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/report.html"):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as http:
        print(f"Report at http://127.0.0.1:{http.server_port}/  (Ctrl+C to stop)", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source",
        nargs="?",
        type=Path,
        help="Result directory or ZIP. Defaults to latest ouro_results_* here.",
    )
    p.add_argument("-o", "--output", type=Path, help="Write to this .html file")
    p.add_argument(
        "--serve",
        type=int,
        nargs="?",
        const=8765,
        help="Serve the report on 127.0.0.1, default port 8765",
    )
    a = p.parse_args()
    if a.source is None:
        sources = [
            x
            for x in Path.cwd().glob("ouro_results_*")
            if (x.is_dir() and (x / "suite.json").is_file())
            or (x.suffix == ".zip" and x.is_file() and not x.with_suffix("").is_dir())
        ]
        if not sources:
            p.error("No ouro_results_* found. Specify a directory or ZIP.")
        a.source = max(sources, key=lambda s: (s / "suite.json" if s.is_dir() else s).stat().st_mtime)
    try:
        path = generate(a.source, a.output)
        if a.serve is not None:
            serve(path, a.serve)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
