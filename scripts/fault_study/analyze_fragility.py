"""The study's analysis (docs/FAULT_STUDY_PLAN.md, with the changes made before the main runs).

    .venv/bin/python scripts/fault_study/analyze_fragility.py results/robustness/scores/study.json \\
        --selection results/robustness/scores/selection.json

A program's exam score is its mean success over the five exam faults. Two groups are compared inside
matched blocks: the test swaps the two labels in every block, over all combinations. The three main
comparisons share one 5% error rate (Holm).
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from dexcoder.exam_faults import EXAM_FAULTS, EXTRA_FAULTS
from dexcoder.faults import PRACTICE_FAULTS

ARMS = ("normal", "warned", "chaos")
MAIN = (("chaos", "warned"), ("chaos", "normal"), ("warned", "normal"))
SUMMARIES = {
    "finger transfer": ("limp_middle_finger", "jammed_middle_finger"),
    "sensor transfer": ("wrong_wrist_sensor",),
    "more distant": ("slippery", "weak_elbow"),
    "non-finger": ("wrong_wrist_sensor", "slippery", "weak_elbow"),
}
STAGES = ("never lifted", "lifted, ended on or off the table", "moved, not finished", "controller error", "scoring error")
MAX_EXACT = 22  # blocks; above this, random label swaps


def load(path: Path, model: str = "sonnet") -> list[dict]:
    """One row per program. Run names: frag_<model>_<task>_<group>_bNN."""
    rows = []
    for name, scores in json.loads(path.read_text())["scores"].items():
        parts = name.split("_")
        if parts[0] != "frag" or parts[1] != model:
            continue
        rate = {c: s["successes"] / s["n"] for c, s in scores.items()}
        row = {"name": name, "kind": parts[2], "arm": parts[3], "block": parts[4], "scores": scores, **rate}
        row["healthy"] = rate["nominal"]
        for key, faults in {"exam": tuple(EXAM_FAULTS), "practice": tuple(PRACTICE_FAULTS), **SUMMARIES}.items():
            if all(f in rate for f in faults):
                row[key] = float(np.mean([rate[f] for f in faults]))
        if "exam" in row:
            row["loss"] = row["exam"] - row["healthy"]
            row["worst"] = min(rate[f] for f in EXAM_FAULTS)
            for f in EXAM_FAULTS:
                row[f"without {f}"] = float(np.mean([rate[g] for g in EXAM_FAULTS if g != f]))
        rows.append(row)
    return rows


def swap_p(d: np.ndarray, rng) -> float:
    """Two-sided p-value of the mean block difference when labels are swapped inside blocks."""
    if len(d) <= MAX_EXACT:
        sums = np.zeros(1)
        for x in d:
            sums = np.concatenate([sums + x, sums - x])
        return float(np.mean(np.abs(sums) >= abs(d.sum()) - 1e-9))
    sums = rng.choice([-1.0, 1.0], (200_000, len(d))) @ d
    return float((1 + np.sum(np.abs(sums) >= abs(d.sum()) - 1e-9)) / 200_001)


def compare(rows: list[dict], arm: str, base: str, key: str, rng) -> dict | None:
    cell = {(r["block"], r["arm"]): r for r in rows if key in r}
    if len(cell) != sum(key in r for r in rows):
        raise ValueError("two programs share one block and group")
    pairs = [(cell[b, arm], cell[b, base]) for b in sorted({r["block"] for r in rows}) if (b, arm) in cell and (b, base) in cell]
    if len(pairs) < 2:
        return None
    d = np.array([a[key] - b[key] for a, b in pairs])
    kinds = np.array([a["kind"] for a, _ in pairs])
    boot = np.zeros(20_000)
    for k in np.unique(kinds):  # resample blocks within task
        x = d[kinds == k]
        boot += rng.choice(x, (len(boot), len(x))).sum(1)
    return {"difference": float(d.mean()), "ci95": np.percentile(boot / len(d), [2.5, 97.5]).tolist(),
            "p": swap_p(d, rng), "blocks": len(d)}


def holm(ps: list[float]) -> list[float]:
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(np.argsort(ps)):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def survival(row: dict, fault: str) -> tuple[int, int]:
    """Layouts solved with the fault, out of the layouts this program solves when healthy."""
    healthy, broken = (row["scores"][c]["per_layout"] for c in ("nominal", fault))
    return sum(h == b == "1" for h, b in zip(healthy, broken, strict=True)), healthy.count("1")


def stage(e: dict) -> str:
    if e["outcome"] == "controller_error":
        return STAGES[3]
    if e["outcome"] in ("sandbox_error", "integrity_mismatch"):
        return STAGES[4]
    if e["first_lift_s"] is None:
        return STAGES[0]
    return STAGES[1] if e["where"] in ("on the table", "off the table") else STAGES[2]


def selection_baseline(rows: list[dict], chosen_on: list[dict], k: int, rule: str) -> float:
    """Expected exam score of the program kept from k normal ones, over every choice of k. The choice
    uses other layouts than the exam score, and whole numbers of solved layouts, so that equal scores tie."""
    pick = {}
    for r in chosen_on:
        if "practice" in r:
            healthy, practice = (sum(r["scores"][c]["successes"] for c in cs) for cs in (("nominal",), PRACTICE_FAULTS))
            pick[r["name"]] = {"healthy": healthy, "practice": practice, "both": len(PRACTICE_FAULTS) * healthy + practice, "random": 0}[rule]
    out = []
    for kind in sorted({r["kind"] for r in rows}):
        normal = [r for r in rows if r["arm"] == "normal" and r["kind"] == kind and r["name"] in pick]
        if len(normal) < k:
            return float("nan")
        groups = []
        for c in combinations(normal, k):
            best = max(pick[r["name"]] for r in c)
            groups.append(np.mean([r["exam"] for r in c if pick[r["name"]] == best]))  # ties: average
        out.append(np.mean(groups))
    return float(np.mean(out))


def text(res: dict | None, p: float | None = None) -> str:
    if res is None:
        return "not enough blocks"
    s = f"{100 * res['difference']:+6.1f} points, 95% interval {100 * res['ci95'][0]:+.1f} to {100 * res['ci95'][1]:+.1f}, {res['blocks']} blocks"
    return s if p is None else f"{s}, p = {res['p']:.4f}, Holm-corrected {p:.4f}{' *' if p < 0.05 else ''}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path)
    ap.add_argument("--selection", type=Path, help="scores of the same programs on other layouts, for the selection baselines")
    ap.add_argument("--model", default="sonnet")
    a = ap.parse_args()
    rng = np.random.default_rng(20261224)
    if a.selection:
        (f1, n1), (f2, n2) = (json.loads(p.read_text())["layouts"] for p in (a.scores, a.selection))
        if max(f1, f2) < min(f1 + n1, f2 + n2):
            raise SystemExit("the selection file uses the same layouts as the exam file")
    rows = load(a.scores, a.model)
    print(f"{len(rows)} programs: " + ", ".join(f"{sum(r['arm'] == x for r in rows)} {x}" for x in ARMS))

    print("\nMAIN: exam score")
    main_tests = [compare(rows, arm, base, "exam", rng) for arm, base in MAIN]
    if all(main_tests):
        for (arm, base), res, p in zip(MAIN, main_tests, holm([r["p"] for r in main_tests]), strict=True):
            print(f"  {arm} vs {base}: {text(res, p)}")

    print("\nMEAN SUCCESS (average of the two tasks)")
    for key in ("healthy", "exam", "practice", "loss", "worst", *SUMMARIES, *EXAM_FAULTS, *PRACTICE_FAULTS, *EXTRA_FAULTS):
        have = [r for r in rows if key in r]
        if have:
            means = {x: np.mean([np.mean([r[key] for r in have if r["arm"] == x and r["kind"] == k]) for k in sorted({r["kind"] for r in have})]) for x in ARMS if any(r["arm"] == x for r in have)}
            print(f"  {key:24s}" + "".join(f"{x} {100 * m:6.1f}   " for x, m in means.items()))

    print("\nSECONDARY: estimates only")
    for arm, base in MAIN:
        shown = {}
        for key in ("healthy", "loss", "worst", *SUMMARIES, *(f"without {f}" for f in EXAM_FAULTS)):
            shown[key] = compare(rows, arm, base, key, rng)
            print(f"  {arm} vs {base}, {key:30s} {text(shown[key])}")
        compare(rows, arm, base, "non-finger", rng)  # not used: keeps the later intervals the same as in the first locked version
        wide = shown["non-finger"]  # the claim uses the interval printed above
        if wide:
            print(f"  -> a claim beyond finger faults is {'allowed' if wide['ci95'][0] > 0 else 'NOT allowed'} for {arm} vs {base}")

    print("\nON LAYOUTS THE PROGRAM SOLVES WHEN HEALTHY, SHARE STILL SOLVED")
    for f in (*EXAM_FAULTS, *PRACTICE_FAULTS):
        cells = {x: np.sum([survival(r, f) for r in rows if r["arm"] == x and f in r], axis=0) for x in ARMS if any(r["arm"] == x and f in r for r in rows)}
        print(f"  {f:24s}" + "".join(f"{x} {100 * s / max(n, 1):5.1f} ({s}/{n})   " for x, (s, n) in cells.items()))

    print("\nWHERE EXAM EPISODES FAIL (share of all exam episodes)")
    for x in ARMS:
        eps = [e for r in rows if r["arm"] == x for f in EXAM_FAULTS if f in r for e in r["scores"][f].get("episodes", [])]
        if eps:
            bad = [stage(e) for e in eps if e["outcome"] != "success"]
            print(f"  {x:8s}" + "   ".join(f"{s}: {100 * bad.count(s) / len(eps):.1f}" for s in STAGES))

    if a.selection:
        chosen_on = load(a.selection, a.model)
        print("\nSELECTION BASELINES: expected exam score of the program kept from k normal ones")
        for rule in ("random", "healthy", "practice", "both"):
            print(f"  by {rule:9s}" + "   ".join(f"k={k}: {100 * selection_baseline(rows, chosen_on, k, rule):.1f}" for k in (2, 4, 8)))

    print("\nEVERY PROGRAM")
    for r in sorted((r for r in rows if "exam" in r), key=lambda r: (r["kind"], r["arm"], -r["exam"])):
        print(f"  {r['name']:34s} healthy {r['healthy']:4.0%}  exam {r['exam']:4.0%}  " + "  ".join(f"{f.split('_')[0]}_{f.split('_')[1][:6] if '_' in f else ''} {r[f]:4.0%}" for f in EXAM_FAULTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
