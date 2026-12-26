"""Compare Opus 5.6's blind predictions with the measured results. Exploratory; see PREDICTION_PLAN.md.

    evaluate.py PREDICTIONS KEY STUDY SELECTION

Rank agreement is Spearman's correlation inside small groups of programs, averaged over the groups. Main number: exam success inside
the six task-and-group cells (10 programs each), where knowing the experimental group cannot help.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

EXAM = ("limp_middle_finger", "jammed_middle_finger", "wrong_wrist_sensor", "slippery", "weak_elbow")
PRACTICE = ("limp_index_finger", "wrong_shoulder_sensor", "late_commands")
ARMS = ("normal", "warned", "chaos")
FEATURES = ("detects_failed_grasp", "retries", "uses_feedback", "adapts_to_faults")


def ranks(x: np.ndarray) -> np.ndarray:
    _, inv, n = np.unique(np.round(x, 9), return_inverse=True, return_counts=True)
    return (np.cumsum(n) - (n - 1) / 2)[inv]  # equal values share their average rank


def unit(x: np.ndarray) -> np.ndarray:
    """Centred ranks of length one, so that a dot product is Spearman's correlation. All equal: zero."""
    r = ranks(x) - (len(x) + 1) / 2
    size = np.linalg.norm(r)
    return r / size if size > 1e-12 else np.zeros(len(x))


def agreement(pred: np.ndarray, real: np.ndarray, groups: list[np.ndarray]) -> float:
    return float(np.mean([unit(pred[g]) @ unit(real[g]) for g in groups]))


def shuffle_p(pred: np.ndarray, real: np.ndarray, groups: list[np.ndarray], rng, n: int = 20_000) -> float:
    """Two-sided: predictions shuffled among the programs of the same group."""
    total = np.zeros(n)
    for g in groups:
        total += rng.permuted(np.tile(unit(pred[g]), (n, 1)), axis=1) @ unit(real[g])
    seen = abs(agreement(pred, real, groups))
    return float((1 + np.sum(np.abs(total / len(groups)) >= seen - 1e-9)) / (n + 1))


def boot(f, groups: list[np.ndarray], rng, n: int = 2000) -> tuple[float, float]:
    """95% interval of f(groups), programs drawn again inside each group."""
    return tuple(np.percentile([f([rng.choice(g, len(g)) for g in groups]) for _ in range(n)], [2.5, 97.5]))


def table(predictions: dict, key: dict, study: dict, selection: dict) -> list[dict]:
    rows = []
    for k, tries in sorted(predictions.items()):
        a = next((t["answer"] for t in tries if t["answer"]), None)
        if a is None:
            continue
        name = key[k]["program"]
        real = {c: 100 * s["successes"] / s["n"] for c, s in study["scores"][name].items()}
        sel = {c: 100 * s["successes"] / s["n"] for c, s in selection["scores"][name].items()}
        rows.append({"name": name, "kind": name.split("_")[2], "arm": name.split("_")[3], "a": a, "real": real,
                     "p_healthy": a["healthy"], "r_healthy": real["nominal"],
                     "p_exam": np.mean([a[f] for f in EXAM]), "r_exam": np.mean([real[f] for f in EXAM]),
                     **{f"p_{f}": a[f] for f in EXAM}, **{f"r_{f}": real[f] for f in EXAM},
                     "b_healthy": sel["nominal"], "b_practice": np.mean([sel[f] for f in PRACTICE]), "b_short": -key[k]["clean_chars"]})
        r = rows[-1]
        r |= {"p_drop": r["p_healthy"] - r["p_exam"], "r_drop": r["r_healthy"] - r["r_exam"], "b_both": 3 * r["b_healthy"] + 3 * r["b_practice"],
              "b_drop": r["b_healthy"] - r["b_practice"]}
    return rows


def report(rows: list[dict]) -> dict:
    rng = np.random.default_rng(20261224)
    v = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    kinds = sorted({r["kind"] for r in rows})
    cells = [np.array([i for i, r in enumerate(rows) if (r["kind"], r["arm"]) == (k, a)]) for k in kinds for a in ARMS]
    tasks = [np.array([i for i, r in enumerate(rows) if r["kind"] == k]) for k in kinds]
    cells, tasks = [g for g in cells if len(g) > 2], [g for g in tasks if len(g) > 2]
    out = {}
    print(f"{len(rows)} programs with a prediction, cells {[len(g) for g in cells]}")
    print("\nRANK AGREEMENT, predicted against measured (1 = same order, 0 = chance)")
    for label, groups in (("inside task and group", cells), ("inside task", tasks)):
        for what in ("exam", "drop", "healthy", *EXAM):
            p, r = v(f"p_{what}"), v(f"r_{what}")
            lo, hi = boot(lambda g: agreement(p, r, g), groups, rng)
            out[label, what] = agreement(p, r, groups), shuffle_p(p, r, groups, rng)
            print(f"  {label:22s} {what:22s} {out[label, what][0]:+.2f}   95% interval {lo:+.2f} to {hi:+.2f}   p = {out[label, what][1]:.4f}{'   <- main number' if (label, what) == ('inside task and group', 'exam') else ''}")
    print("\nSIMPLE RULES on the same programs (healthy and practice-fault scores are from other layouts)")
    for label, groups in (("inside task and group", cells), ("inside task", tasks)):
        for what, rules in (("exam", ("b_healthy", "b_practice", "b_both", "b_short")), ("drop", ("b_drop",))):
            for rule in rules:
                p, b, r = v(f"p_{what}"), v(rule), v(f"r_{what}")
                lo, hi = boot(lambda g: agreement(p, r, g) - agreement(b, r, g), groups, rng)
                out[label, what, rule] = agreement(b, r, groups)
                print(f"  {label:22s} {what:5s} by {rule[2:]:9s} {out[label, what, rule]:+.2f}   Opus minus this rule {agreement(p, r, groups) - out[label, what, rule]:+.2f}, 95% interval {lo:+.2f} to {hi:+.2f}")
    print("\nSIZE OF THE ERRORS, mean absolute, in points")
    for what in ("healthy", "exam", "drop"):
        p, r = v(f"p_{what}"), v(f"r_{what}")
        const = np.array([np.mean([r[j] for j in g if j != i]) for i in range(len(rows)) for g in tasks if i in g])
        out["error", what] = float(np.mean(np.abs(p - r))), float(np.mean(np.abs(const - r)))
        print(f"  {what:8s} Opus {out['error', what][0]:5.1f}   always the mean of the other programs of the task {out['error', what][1]:5.1f}   Opus is on average {np.mean(p - r):+.1f} off")
    worst = [{f for f in EXAM if r["real"][f] == min(r["real"][g] for g in EXAM)} for r in rows]
    hit = np.mean([r["a"]["biggest_vulnerability"] in w for r, w in zip(rows, worst, strict=True)])
    usual = []
    for i, r in enumerate(rows):
        others = Counter(f for j, w in enumerate(worst) if j != i and rows[j]["kind"] == r["kind"] for f in w)
        usual.append(max(EXAM, key=lambda f: others[f]) in worst[i])
    out["worst fault"] = float(hit), float(np.mean([len(w) / 5 for w in worst])), float(np.mean(usual))
    print(f"\nBIGGEST VULNERABILITY named correctly: Opus {100 * hit:.0f}%, a random guess {100 * out['worst fault'][1]:.0f}%, always the usual worst fault of the task {100 * out['worst fault'][2]:.0f}%")
    print(f"  Opus named {dict(Counter(r['a']['biggest_vulnerability'] for r in rows))}")
    print("\nGROUP MEANS, predicted / measured")
    for a in ARMS:
        i = [k for k, r in enumerate(rows) if r["arm"] == a]
        print(f"  {a:7s}" + "   ".join(f"{w} {v('p_' + w)[i].mean():5.1f} / {v('r_' + w)[i].mean():5.1f}" for w in ("healthy", "exam", "drop"))
              + "   says yes: " + ", ".join(f"{f} {sum(rows[k]['a'][f] for k in i)}/{len(i)}" for f in FEATURES))
    return out


def main() -> int:
    pred, key, study, selection = (json.loads(Path(p).read_text()) for p in sys.argv[1:5])
    if study["layouts"] != [320000, 50] or selection["layouts"] != [330000, 50]:
        raise SystemExit("wrong layouts")
    report(table(pred, key, study, selection))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
