"""Shared result formats. No third-party dependency for SSD measurements."""

import csv
import json
import math
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

MIB, GIB = 1 << 20, 1 << 30


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as out:
        csvout = csv.DictWriter(out, fieldnames=list(rows[0]))
        csvout.writeheader()
        csvout.writerows(rows)


def qtile(xs, q):
    """Nearest-rank percentile."""
    a = sorted(xs)
    return a[max(0, math.ceil(len(a) * q) - 1)]


def meta():
    return dict(
        utc=datetime.now(timezone.utc).isoformat(),
        system=platform.platform(),
        python=platform.python_version(),
        host=platform.node(),
        pid=os.getpid(),
    )


def new_folder(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path
