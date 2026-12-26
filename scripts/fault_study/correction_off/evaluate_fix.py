"""Does switching the sensor correction off help, and did Opus 5.6 predict for which programs? Exploratory; see PLAN.md.

    evaluate_fix.py PREDICTIONS EARLIER_PREDICTIONS KEY MEASURED

MEASURED: {anonymous ID: {"original healthy" | "original soft" | "off healthy" | "off soft": {"success": [50 x 0/1], "correction_deg": [50 numbers]}}}.
correction_deg is the largest correction the program held at any time (for "off": the one it would have used).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "prediction"))
from evaluate import agreement, boot, shuffle_p  # noqa: E402  (locked with the first experiment)

LIMIT_DEG = 2.0
CONDITIONS = ("original healthy", "original soft", "off healthy", "off soft")


def table(pred: dict, earlier: dict, key: dict, measured: dict) -> list[dict]:
    rows = []
    for p in sorted(measured):
        m, name, a = measured[p], key[p]["program"], (pred.get(p) or {}).get("answer")
        h0, s0, h1, s1 = (100 * float(np.mean(m[c]["success"])) for c in CONDITIONS)
        wrong = {c: 100 * float(np.mean(np.array(m[c]["correction_deg"]) >= LIMIT_DEG)) for c in CONDITIONS[:2]}
        old = next(t["answer"] for t in earlier[p] if t["answer"])
        r = {"p": p, "name": name, "kind": name.split("_")[2], "arm": name.split("_")[3], "a": a, "h0": h0, "s0": s0, "h1": h1, "s1": s1,
             "wrong": wrong["original soft"], "wrong_healthy": wrong["original healthy"], "rescue": s1 - s0, "healthy_change": h1 - h0, "net": (s1 - s0) - (h1 - h0),
             # three simple rules: Opus's own earlier answer read as "everything lost comes back", full recovery, no recovery
             "earlier_wrong": 100 - old["weak_elbow"], "earlier_s1": old["healthy"], "earlier_net": old["healthy"] - old["weak_elbow"],
             "full_wrong": 100 - s0, "full_s1": h0, "full_net": h0 - s0, "none_s1": s0, "none_net": 0.0}
        if a:
            r |= {"opus_wrong": a["wrong_correction"], "opus_s1": a["soft_elbow_off"], "opus_net": (a["soft_elbow_off"] - a["soft_elbow"]) - (a["healthy_off"] - a["healthy"])}
        rows.append(r)
    return rows


def split(rows: list[dict], *by: str) -> list[np.ndarray]:
    names = sorted({tuple(r[b] for b in by) for r in rows})
    return [g for g in (np.array([i for i, r in enumerate(rows) if tuple(r[b] for b in by) == n]) for n in names) if len(g) > 2]


def report(rows: list[dict]) -> dict:
    rng, out = np.random.default_rng(20261225), {}

    def col(rs, k):
        return np.array([r[k] for r in rs], float)

    cells = split(rows, "kind", "arm")
    print(f"{len(rows)} programs, cells {[len(g) for g in cells]}\n\nTHE INTERVENTION, all programs (no predictions involved)")
    for k, label in (("wrong", "soft elbow: layouts with a wrong correction of 2 degrees or more, %"), ("wrong_healthy", "healthy: the same, %"), ("s0", "soft elbow, original, % solved"),
                     ("s1", "soft elbow, correction off"), ("rescue", "soft elbow, change"), ("h0", "healthy, original"), ("h1", "healthy, correction off"),
                     ("healthy_change", "healthy, change"), ("net", "net rescue: soft-elbow change minus healthy change")):
        x = col(rows, k)
        lo, hi = boot(lambda g: np.mean(x[np.concatenate(g)]), cells, rng)  # noqa: B023
        out["mean", k] = float(x.mean()), lo, hi
        print(f"  {label:75s} {x.mean():+6.1f}   95% interval {lo:+.1f} to {hi:+.1f}" + "   " + "  ".join(f"{a} {x[[i for i, r in enumerate(rows) if r['arm'] == a]].mean():.1f}" for a in sorted({r['arm'] for r in rows})))
    lost = sum(r["h0"] - r["s0"] for r in rows)
    out["share back"] = sum(r["rescue"] for r in rows) / lost if lost > 0 else float("nan")
    print(f"  share of the success lost to the soft elbow that comes back: {100 * out['share back']:.0f}%")

    rs = [r for r in rows if r["a"]]
    if len(rs) < 10:
        print("\ntoo few predictions")
        return out
    cells, tasks, everyone = split(rs, "kind", "arm"), split(rs, "kind"), [np.arange(len(rs))]
    print(f"\nPREDICTIONS for {len(rs)} programs; Opus was told the suspected cause\n\nRANK AGREEMENT, predicted against measured (1 = same order, 0 = chance)")
    for what, real in (("wrong", "wrong"), ("s1", "s1"), ("net", "net")):
        x, y = col(rs, f"opus_{what}"), col(rs, real)
        for label, groups in (("inside task and group", cells), ("inside task", tasks), ("all together", everyone)):
            lo, hi = boot(lambda g: agreement(x, y, g), groups, rng)  # noqa: B023
            out["rank", what, label] = agreement(x, y, groups), shuffle_p(x, y, groups, rng)
            print(f"  {what:6s} {label:22s} {out['rank', what, label][0]:+.2f}   95% interval {lo:+.2f} to {hi:+.2f}   p = {out['rank', what, label][1]:.4f}"
                  + ("   <- main number" if label == "inside task and group" and what != "net" else ""))
        for rule in ("earlier", "full", "none"):
            if f"{rule}_{what}" in rs[0]:
                b = col(rs, f"{rule}_{what}")
                lo, hi = boot(lambda g: agreement(x, y, g) - agreement(b, y, g), cells, rng)  # noqa: B023
                out["rank", what, rule] = agreement(b, y, cells)
                print(f"  {what:6s} rule {rule:8s} inside task and group {out['rank', what, rule]:+.2f}   Opus minus rule {agreement(x, y, cells) - out['rank', what, rule]:+.2f}, 95% interval {lo:+.2f} to {hi:+.2f}")
    a, b = (out["rank", w, "inside task and group"][1] for w in ("wrong", "s1"))
    out["holm"] = {"wrong": min(1, 2 * a) if a <= b else max(a, min(1, 2 * b)), "s1": min(1, 2 * b) if b < a else max(b, min(1, 2 * a))}
    print(f"  p-values of the two main numbers, corrected for two (Holm): wrong {out['holm']['wrong']:.4f}, s1 {out['holm']['s1']:.4f}")
    print("\nSIZE OF THE ERRORS, mean absolute, in points (rules 'full' and 'none' may use measured scores that Opus did not get)")
    for what in ("s1", "net"):
        y, e = col(rs, what), np.abs(col(rs, f"opus_{what}") - col(rs, what))
        out["error", what, "opus"] = float(e.mean())
        print(f"  {what:4s} Opus {e.mean():5.1f}")
        for rule in ("earlier", "full", "none"):
            d = e - np.abs(col(rs, f"{rule}_{what}") - y)
            lo, hi = boot(lambda g: np.mean(d[np.concatenate(g)]), cells, rng)  # noqa: B023
            out["error", what, rule] = float((e - d).mean()), lo, hi
            print(f"       {rule:8s} {(e - d).mean():5.1f}   Opus minus rule {d.mean():+.1f}, 95% interval {lo:+.1f} to {hi:+.1f}{'   Opus is better' if hi < 0 else ''}")
    out["tell"] = {w: out["rank", w, "inside task and group"][0] > 0 and out["holm"][w] < 0.05 for w in ("wrong", "s1")}
    # always answering 50 can have small errors too, so "useful" also needs the programs to be told apart
    out["useful"] = out["tell"]["s1"] and all(out["error", "s1", r][2] < 0 for r in ("earlier", "full", "none"))
    print(f"\nVERDICT by the locked rules: can tell which programs get a wrong correction: {out['tell']['wrong']}; can tell which work with the correction off: {out['tell']['s1']}; "
          f"useful (that, and smaller errors than all three rules): {out['useful']}")
    print("\nEVERY PROGRAM: predicted / measured")
    for r in sorted(rows, key=lambda r: (r["kind"], r["arm"], r["p"])):
        q = r["a"] or {}
        print(f"  {r['p']} {r['kind']:5s} {r['arm']:6s} wrong {q.get('wrong_correction', '-'):>3} / {r['wrong']:3.0f}   healthy {q.get('healthy', '-'):>3} / {r['h0']:3.0f}   soft {q.get('soft_elbow', '-'):>3} / {r['s0']:3.0f}"
              f"   healthy off {q.get('healthy_off', '-'):>3} / {r['h1']:3.0f}   soft off {q.get('soft_elbow_off', '-'):>3} / {r['s1']:3.0f}")
    return out


def main() -> int:
    report(table(*(json.loads(Path(p).read_text()) for p in sys.argv[1:5])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
