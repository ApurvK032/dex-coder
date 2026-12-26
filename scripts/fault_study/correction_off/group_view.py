"""Exploratory, not planned: soft-elbow success of all 60 programs if the 34 table-touch programs run with their sensor correction off."""
import json, random
from pathlib import Path
h = Path(__file__).resolve().parents[3] / "results/robustness"
m = json.loads((h / "correction_off/measured.json").read_text()); key = json.loads((h / "prediction/key.json").read_text()); s = json.loads((h / "scores/study.json").read_text())["scores"]
off = {key[p]["program"]: 2 * sum(c["off soft"]["success"]) for p, c in m.items()}
orig = {p: 2 * x["weak_elbow"]["successes"] for p, x in s.items()}
for p, c in m.items(): assert orig[key[p]["program"]] == 2 * sum(c["original soft"]["success"]), p
table = {}
for p in orig:
    _, _, task, group, block = p.split("_"); table[(task, block, group)] = (orig[p], off.get(p, orig[p]))
blocks = {t: sorted({b for (tt, b, _) in table if tt == t}) for t in ("sort", "stack")}; rng = random.Random(3)
def mean(pick, f): return sum(sum(f(t, b) for b in pick[t]) / len(pick[t]) for t in pick) / 2
def ci(f):
    d = sorted(mean({t: [rng.choice(bs) for _ in bs] for t, bs in blocks.items()}, f) for _ in range(10000)); return f"{mean(blocks, f):+.1f} [{d[250]:+.1f}, {d[9750]:+.1f}]"
for i, n in ((0, "original"), (1, "correction off")):
    print(n, {g: round(mean(blocks, lambda t, b: table[t, b, g][i]), 1) for g in ("normal", "warned", "chaos")})
    for a, b_ in (("warned", "normal"), ("chaos", "normal"), ("chaos", "warned")): print("  ", a, "-", b_, ci(lambda t, b: table[t, b, a][i] - table[t, b, b_][i]))
