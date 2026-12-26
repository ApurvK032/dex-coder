"""Score finished controllers on healthy and broken robots. No API calls.

    .venv/bin/python scripts/fault_study/score_faults.py --set check50 --controllers results/controllers/sort_*.py \\
        --conditions nominal limp_index_finger --layouts 310000 50 --workers 8

Every (controller, condition) pair is one job: each layout runs in its own sandboxed process, then the
trusted side replays and judges it. Finished pairs are skipped, so the same command resumes. Results go to
outputs/scores/<set>.json.
"""

import argparse
import json
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from dexcoder import trials as T
from dexcoder.agent import RUNS_DIR, finished
from dexcoder.evaluate import scan_code
from dexcoder.exam_faults import EXAM_FAULTS, EXTRA_FAULTS, SENSITIVITY_FAULTS
from dexcoder.faults import PRACTICE_FAULTS
from dexcoder.tasks import PRACTICE_SEEDS, TASK_KINDS

REPO = Path(__file__).resolve().parents[2]
GROUPS = {"practice": list(PRACTICE_FAULTS), "exam": list(EXAM_FAULTS), "extra": list(EXTRA_FAULTS),
          "sensitivity": list(SENSITIVITY_FAULTS)}


def detail(e: T.Episode) -> dict:
    """What happened to the cube the instruction names first, for the failure analysis."""
    color = next((w for w in (e.instruction or "").split() if w in e.blocks), None)
    cube = e.blocks.get(color, {})
    return {"seed": e.seed, "outcome": e.outcome, "time": e.sim_time, "first_lift_s": e.first_lift_s,
            "max_lift_cm": cube.get("max_lift_cm"), "moved_cm": cube.get("moved_cm"), "where": cube.get("where"),
            "closest_m": e.min_site_to_target, "error": e.error[-600:] if e.error else None}


def job(controller: str, kind: str, condition: str, seeds: list[int], out: str, scratch: str) -> tuple[str, dict]:
    faulty = any(condition in names for names in GROUPS.values())
    start = time.time()
    # One fresh process per layout. Memory of earlier layouts is not freed, so 50 layouts in one process hit
    # the 4 GB limit partway through for programs that build their own simulators (found 24 December 2026).
    episodes = []
    for seed in seeds:
        episodes += T.run_trials(controller, kind, f"fault:{condition}" if faulty else condition, [seed], Path(scratch), workers=1, keep_trajectories=False)
        shutil.rmtree(scratch, ignore_errors=True)
    res = {"successes": sum(e.outcome == "success" for e in episodes), "n": len(episodes),
           "outcomes": T.outcome_counts(episodes), "per_layout": "".join("1" if e.outcome == "success" else "0" for e in episodes),
           "episodes": [detail(e) for e in episodes], "wall_s": round(time.time() - start, 1)}
    Path(out + ".tmp").write_text(json.dumps(res))
    Path(out + ".tmp").replace(out)  # a part exists only when it is whole
    return out, res


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True)
    p.add_argument("--controllers", nargs="*", default=[], help="controller files; the name must contain the task")
    p.add_argument("--runs", nargs="*", default=[], metavar="PREFIX", help="every finished run whose name starts with PREFIX")
    p.add_argument("--conditions", nargs="+", required=True, help="condition names, or practice / exam / extra for a whole group")
    p.add_argument("--layouts", nargs=2, type=int, required=True, metavar=("FIRST", "COUNT"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    seeds = list(range(a.layouts[0], a.layouts[0] + a.layouts[1]))
    if not set(seeds).isdisjoint(PRACTICE_SEEDS):
        raise SystemExit("score on layouts the agents could not practise on")
    conditions = [c for name in a.conditions for c in GROUPS.get(name, [name])]
    parts = REPO / "outputs" / "scores" / a.set
    parts.mkdir(parents=True, exist_ok=True)
    jobs, code = [], {}
    paths = {Path(c).stem: Path(c) for c in a.controllers}
    for d in sorted(RUNS_DIR.iterdir()) if a.runs else []:
        if d.name.startswith(tuple(a.runs)) and finished(d.name):  # void attempts are never scored
            paths[re.sub(r"_r\d$", "", d.name)] = d / "controller.py"
    for name, path in paths.items():
        if not path.exists():  # the agent finished without a controller: zero everywhere
            for c in conditions:
                (parts / f"{name}__{c}__{a.layouts[0]}_{a.layouts[1]}.json").write_text(
                    json.dumps({"successes": 0, "n": len(seeds), "outcomes": {"no_controller": len(seeds)}, "per_layout": "0" * len(seeds)}))
            continue
        kind = next(k for k in TASK_KINDS if k in name.split("_"))
        code[name] = {"kind": kind, "flags": scan_code(path.read_text())}
        for c in conditions:
            part = parts / f"{name}__{c}__{a.layouts[0]}_{a.layouts[1]}.json"
            if not part.exists():
                jobs.append((str(path.resolve()), kind, c, seeds, str(part), str(parts / f"tmp_{name}__{c}")))
    print(f"{len(jobs)} jobs, {len(jobs) * len(seeds)} episodes", flush=True)
    start = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for i, f in enumerate(as_completed([pool.submit(job, *j) for j in jobs]), 1):
            f.result()
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} jobs, {time.time() - start:.0f} s", flush=True)
    result = {"layouts": a.layouts, "controllers": code, "scores": {}}
    for part in sorted(parts.glob(f"*__{a.layouts[0]}_{a.layouts[1]}.json")):
        name, condition, _ = part.stem.split("__")
        result["scores"].setdefault(name, {})[condition] = json.loads(part.read_text())
    out = REPO / "outputs" / "scores" / f"{a.set}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", out.relative_to(REPO), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
