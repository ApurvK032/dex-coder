"""Write a study plan: runs in matched blocks, in random order inside each block.

    .venv/bin/python scripts/fault_study/make_plan.py --model sonnet --arms normal warned chaos --blocks 16 \\
        --max-usd 3 --out configs/fragility_sonnet.json

One block is every group once on one task; blocks alternate between sort and stack. Stopping early
therefore leaves the groups balanced to within one unfinished block.
"""

import argparse
import json
import random
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--arms", nargs="+", required=True)
p.add_argument("--blocks", type=int, required=True)
p.add_argument("--max-usd", type=float, required=True)
p.add_argument("--first", type=int, default=1, help="number of the first block")
p.add_argument("--seed", type=int, default=20261224)
p.add_argument("--prefix", default="frag")
p.add_argument("--out", required=True)
a = p.parse_args()
rng = random.Random(f"{a.seed}-{a.model}-{a.first}")
runs = []
for b in range(a.first, a.first + a.blocks):
    kind = ("sort", "stack")[(b - 1) % 2]
    for arm in rng.sample(a.arms, len(a.arms)):
        runs.append({"run_id": f"{a.prefix}_{a.model}_{kind}_{arm}_b{b:02d}", "kind": kind, "model": a.model, "arm": arm,
                     "max_turns": 40, "max_usd": a.max_usd})
Path(a.out).write_text(json.dumps(runs, indent=1) + "\n")
print(len(runs), "runs")
