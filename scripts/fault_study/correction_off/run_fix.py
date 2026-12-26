"""Run the 34 programs with and without their sensor correction. No API calls. Resumable: finished parts are skipped.

    run_fix.py run [--workers 8]     all jobs; parts go to outputs/intervention/parts
    run_fix.py collect               parts -> outputs/intervention/measured.json (published as results/robustness/correction_off/measured.json), and the two technical checks
    run_fix.py smoke                 one layout outside the experiment, healthy robot, two programs; prints no outcome
    run_fix.py retries FILE...       the layouts the main scoring's rule allows to run once more, one after the other
"""

import json
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO, HERE = Path(__file__).resolve().parents[3], Path(__file__).resolve().parent
DATA = REPO / "results" / "robustness"
sys.path[:0] = [str(HERE), str(HERE.parent)]
from predict_fix import VARIABLE  # noqa: E402

from dexcoder import trials as T  # noqa: E402

OUT = REPO / "outputs" / "intervention"
LAYOUTS = list(range(320000, 320050))
JOBS = {("original", "healthy"): "nominal", ("original", "soft"): "fault:weak_elbow", ("off", "healthy"): "nominal", ("off", "soft"): "fault:weak_elbow",
        ("off", "wrong shoulder"): "fault:wrong_shoulder_sensor"}
KEY = json.loads((DATA / "prediction/key.json").read_text())


def job(p: str, version: str, condition: str, seeds: list[int], out: str | None) -> dict:
    scratch, eps = OUT / "tmp" / f"{p}_{version}_{condition.replace(' ', '_')}", []
    for seed in seeds:  # one fresh process per layout, as in the main scoring
        eps += T.run_trials(str(DATA / "correction_off/controllers" / f"{p}_{version}.py"), KEY[p]["program"].split("_")[2], JOBS[version, condition], [seed], scratch, workers=1, keep_trajectories=False)
        shutil.rmtree(scratch, ignore_errors=True)
    corr = [[float(x.split()[1]) for x in e.output.splitlines() if x.startswith("CORRECTION")] for e in eps]
    res = {"seeds": seeds, "success": [int(e.outcome == "success") for e in eps], "outcome": [e.outcome for e in eps], "time": [e.sim_time for e in eps],
           "correction_deg": [max(c, default=None) for c in corr], "error": [e.error[-300:] if e.error else None for e in eps], "output_cut": [("characters of output dropped" in e.output) for e in eps]}
    if out:
        Path(out).write_text(json.dumps(res))
    return res


def run(workers: int) -> None:
    parts = OUT / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    todo = [(p, v, c, LAYOUTS, str(f)) for p in VARIABLE for v, c in JOBS if not (f := parts / f"{p}__{v}__{c.replace(' ', '_')}.json").exists()]
    random.Random(1).shuffle(todo)
    print(f"{len(todo)} jobs, {50 * len(todo)} episodes", flush=True)
    start = time.time()
    with ProcessPoolExecutor(workers) as pool:
        for i, f in enumerate(as_completed([pool.submit(job, *j) for j in todo]), 1):
            f.result()
            if i % 10 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} jobs, {time.time() - start:.0f} s", flush=True)


def collect() -> int:
    study = json.loads((DATA / "scores/study.json").read_text())["scores"]
    measured, bad = {}, []
    for p in VARIABLE:
        m = {f"{v} {c}": json.loads((OUT / "parts" / f"{p}__{v}__{c.replace(' ', '_')}.json").read_text()) for v, c in JOBS}
        assert all(x["seeds"] == LAYOUTS for x in m.values())
        for label, name in (("original healthy", "nominal"), ("original soft", "weak_elbow")):
            before = [(e["outcome"], e["time"]) for e in study[KEY[p]["program"]][name]["episodes"]]
            bad += [(p, label, s) for s, a, b in zip(LAYOUTS, before, zip(m[label]["outcome"], m[label]["time"], strict=True), strict=True) if tuple(a) != tuple(b)]
        for label, x in m.items():
            bad += [(p, label, s, "correction not zero or missing") for s, d in zip(LAYOUTS, x["correction_deg"], strict=True) if d is None or (label.startswith("off") and d != 0.0)]
            bad += [(p, label, s, "output cut") for s, cut in zip(LAYOUTS, x["output_cut"], strict=True) if cut]
            bad += [(p, label, s, e) for s, e in zip(LAYOUTS, x["error"], strict=True) if e]
        measured[p] = m
    (OUT / "measured.json").write_text(json.dumps(measured) + "\n")
    print(f"original versions: {2 * 50 * len(VARIABLE)} episodes compared with the main scoring; things to look at: {len(bad)}")
    for b in bad[:40]:
        print("  ", b)
    a = sum(study[KEY[p]["program"]]["wrong_shoulder_sensor"]["successes"] for p in VARIABLE) / 50 / len(VARIABLE)
    b = sum(sum(m["off wrong shoulder"]["success"]) for m in measured.values()) / 50 / len(VARIABLE)
    print(f"control, real wrong shoulder sensor: original {100 * a:.1f}% solved (main scoring), correction off {100 * b:.1f}%")
    return 0


def retries(files: list[str]) -> None:
    import score_faults as F

    paths = {f.stem: f for f in (DATA / "controllers").glob("*.py")}
    todo = [(Path(f).stem, r) for f in files for r in json.loads(Path(f).read_text())]
    print(f"{len(todo)} layouts to run once more, alone", flush=True)
    if len(todo) > 20:
        raise SystemExit("more than 20: look at them first")
    done = []
    for source, r in todo:
        _, x = F.job(str(paths[r["program"]].resolve()), r["program"].split("_")[2], r["condition"], [r["seed"]], str(OUT / "retry_part.json"), str(OUT / "tmp" / "retry"))
        done.append({"source": source, **r, "result": x["episodes"][0]})
        print(source, r["program"], r["condition"], r["seed"], "->", x["episodes"][0]["outcome"], f"{x['wall_s']} s", (x["episodes"][0]["error"] or "")[-120:], flush=True)
    (OUT / "retries.json").write_text(json.dumps(done, indent=1) + "\n")


def main() -> int:
    step = sys.argv[1]
    if step == "run":
        run(int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif step == "collect":
        return collect()
    elif step == "retries":
        retries(sys.argv[2:])
    elif step == "smoke":
        for p in ("p02", "p51"):
            a, b = (job(p, v, "healthy", [340001], None) for v in ("original", "off"))
            print(p, "errors", [x["error"][0] for x in (a, b)], "corrections", a["correction_deg"], b["correction_deg"], "same ending", (a["outcome"], a["time"]) == (b["outcome"], b["time"]), "output cut", a["output_cut"], b["output_cut"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
