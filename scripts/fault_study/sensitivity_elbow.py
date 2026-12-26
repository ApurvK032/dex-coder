"""Sensitivity check, not planned: does the main result change with an elbow that really has no gravity support?

    .venv/bin/python scripts/fault_study/sensitivity_elbow.py results/robustness/scores/study.json results/robustness/scores/elbow.json

The planned exam fault weak_elbow kept its gravity support by mistake. Here unsupported_elbow takes its place in the
exam score. Same programs, layouts and method as the main analysis. Estimates only: the main result stays the planned one.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from dexcoder.exam_faults import EXAM_FAULTS

spec = importlib.util.spec_from_file_location("analysis", Path(__file__).with_name("analyze_fragility.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def merge(rows: list[dict], elbow: dict) -> list[dict]:
    if {r["name"] for r in rows} != set(elbow):
        raise SystemExit("the two files hold different programs")
    for r in rows:
        s = elbow[r["name"]]["unsupported_elbow"]
        r["unsupported_elbow"] = s["successes"] / s["n"]
        r["exam, unsupported elbow"] = float(np.mean([r["unsupported_elbow"] if f == "weak_elbow" else r[f] for f in EXAM_FAULTS]))
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("scores", type=Path)
    p.add_argument("elbow", type=Path)
    a = p.parse_args()
    d = json.loads(a.elbow.read_text())
    if d["layouts"] != json.loads(a.scores.read_text())["layouts"]:
        raise SystemExit("the two files use different layouts")
    rows, rng = merge(A.load(a.scores), d["scores"]), np.random.default_rng(20261224)
    for key in ("weak_elbow", "unsupported_elbow", "exam", "exam, unsupported elbow"):
        print(f"{key:26s}" + "".join(f"{x} {100 * np.mean([r[key] for r in rows if r['arm'] == x]):6.1f}   " for x in A.ARMS))
        for arm, base in A.MAIN:
            print(f"    {arm} vs {base}: {A.text(A.compare(rows, arm, base, key, rng))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
