"""Second calculation of the switched-off result, written separately from evaluate_fix.py. Only the parts marked 'locked rule' were planned; the rest is exploratory."""
import json, random
from pathlib import Path
here = Path(__file__).resolve().parents[3] / "results/robustness"
m = json.loads((here / "correction_off/measured.json").read_text())
key = json.loads((here / "prediction/key.json").read_text())
def info(p):
    k = key[p]
    s = json.dumps(k)
    return ("sort" if "sort" in s else "stack"), next(g for g in ("warned", "chaos", "normal") if g in s)
rows = {}
for p, c in m.items():
    pct = lambda name: 100 * sum(c[name]["success"]) / len(c[name]["success"])
    assert all(c[n]["seeds"] == list(range(320000, 320050)) for n in c)
    rows[p] = dict(task=info(p)[0], group=info(p)[1], h0=pct("original healthy"), h1=pct("off healthy"), s0=pct("original soft"), s1=pct("off soft"), w1=pct("off wrong shoulder"),
                   wrong=100 * sum(x >= 2 for x in c["original soft"]["correction_deg"]) / 50)
mean = lambda xs: sum(xs) / len(xs)
rng = random.Random(7)
def boot(f, names, n=10000):
    cells = {}
    for p in names: cells.setdefault((rows[p]["task"], rows[p]["group"]), []).append(p)
    out = sorted(f([rng.choice(c) for c in cells.values() for _ in c]) for _ in range(n))
    return f"{f(names):6.1f} [{out[int(.025*n)]:.1f}, {out[int(.975*n)]:.1f}]"
allp = list(rows)
col = lambda k: (lambda ps: mean([rows[p][k] for p in ps]))
net = lambda ps: mean([rows[p]["s1"] - rows[p]["s0"] - rows[p]["h1"] + rows[p]["h0"] for p in ps])
share = lambda ps: 100 * net(ps) / mean([rows[p]["h0"] - rows[p]["s0"] for p in ps])
print(len(allp), "programs")
for k in ("wrong", "s0", "s1", "h0", "h1", "w1"): print(k, boot(col(k), allp))
print("net rescue (locked rule)", boot(net, allp)); print("share back, % (locked rule; interval not planned)", boot(share, allp))
for g in ("warned", "chaos"):
    ps = [p for p in allp if rows[p]["group"] == g]
    print(g, len(ps), {k: round(col(k)(ps), 1) for k in ("wrong", "s0", "s1", "h0", "h1", "w1")}, "net", boot(net, ps), "share", boot(share, ps))
print("\nEXPLORATORY: soft-elbow layouts, by whether the original version held a wrong correction")
for name, test in (("wrong correction", lambda x: x >= 2), ("none", lambda x: x < 2)):
    ep = [(a, b) for c in m.values() for a, b, d in zip(c["original soft"]["success"], c["off soft"]["success"], c["original soft"]["correction_deg"]) if test(d)]
    print(f"  {name}: {len(ep)} layouts; original {100*mean([a for a,_ in ep]):.1f}%, off {100*mean([b for _,b in ep]):.1f}%; fixed {sum(b>a for a,b in ep)}, broken {sum(a>b for a,b in ep)}")
lost = [(c["original soft"]["correction_deg"][i] >= 2) for c in m.values() for i in range(50) if not c["original soft"]["success"][i]]
print(f"  failures of the original version: {len(lost)}, with a wrong correction {sum(lost)} ({100*mean(lost):.1f}%)")
hi = [p for p in allp if rows[p]["wrong"] >= 50]; lo = [p for p in allp if rows[p]["wrong"] < 50]
for n, ps in (("fooled in at least half the layouts", hi), ("less often", lo)):
    print(f"  programs {n}: {len(ps)}; soft elbow {col('s0')(ps):.1f} -> {col('s1')(ps):.1f}; healthy {col('h0')(ps):.1f}")
print("  programs gaining 20+ points:", sum(r["s1"]-r["s0"] >= 20 for r in rows.values()), " losing 5+:", [p for p, r in rows.items() if r["s1"]-r["s0"] <= -5], " still 0 with it off:", [p for p, r in rows.items() if r["s1"] == 0])
