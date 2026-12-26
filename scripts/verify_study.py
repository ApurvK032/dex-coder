"""Check the published fault study from its own files: nothing missing, repeated runs equal, every recorded error accounted for.

    python3 scripts/verify_study.py

Python 3.9 or newer, no packages, no simulator, no network. Exit code 1 if anything is wrong. Three different questions, answered apart:

1. STRUCTURE    Is every planned episode there, and is every program the submitted one?
2. REPRODUCED   Do later runs of the same program on the same layout give the same episode?
3. EXCEPTIONS   Which episodes ended with an error, and what happened when they were run once more?

It also shows both ways to say how much success came back when the sensor correction was switched off.
"""

import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results" / "robustness"
GROUPS = ("normal", "warned", "chaos")
PROGRAMS = {f"frag_sonnet_{'sort' if b % 2 else 'stack'}_{g}_b{b:02d}" for b in range(1, 21) for g in GROUPS}
PRACTICE = ("limp_index_finger", "wrong_shoulder_sensor", "late_commands")
EXAM = ("limp_middle_finger", "jammed_middle_finger", "wrong_wrist_sensor", "slippery", "weak_elbow")
EXTRA = ("jammed_index_finger", "locked_wrist_roll", "locked_wrist_pitch")
PLANNED = {  # part of the study: file, first layout, conditions
    "main": ("study", 320000, ("nominal", *PRACTICE, *EXAM)),
    "extra": ("study", 320000, EXTRA),
    "selection": ("selection", 330000, ("nominal", *PRACTICE)),
    "elbow": ("elbow", 320000, ("unsupported_elbow",)),
}
ERRORS = ("controller_error", "sandbox_error", "integrity_mismatch", "no_controller")
FOLLOW_UP = ("original healthy", "original soft", "off healthy", "off soft", "off wrong shoulder")
SAME_FAULT = {"healthy": "nominal", "soft": "weak_elbow", "shoulder": "wrong_shoulder_sensor"}


def load(data=DATA):
    read = lambda name: json.loads((data / name).read_text(encoding="utf-8"))  # noqa: E731
    with (data / "controllers" / "index.csv").open(encoding="utf-8", newline="") as f:
        index = {r["controller"]: r for r in csv.DictReader(f)}
    return {"scores": {f: read(f"scores/{f}.json")["scores"] for f in ("study", "selection", "elbow")}, "index": index,
            "measured": read("correction_off/measured.json"), "retries": read("correction_off/retries.json"), "p29": read("p29_summary.json")}


def structure(d, data=DATA):
    """Wrong or missing things, and the number of episodes per part."""
    wrong, n = [], Counter()
    for part, (file, first, conditions) in PLANNED.items():
        scores = d["scores"][file]
        if set(scores) != PROGRAMS:
            wrong.append(f"{file}.json: not exactly the 60 planned programs")
        for name in sorted(PROGRAMS & set(scores)):
            for c in conditions:
                r = scores[name].get(c, {})
                episodes = r.get("episodes", [])
                n[part] += len(episodes)
                if [e["seed"] for e in episodes] != list(range(first, first + 50)):
                    wrong.append(f"{part}: {name} {c} does not hold exactly the 50 planned layouts")
                elif sum(e["outcome"] == "success" for e in episodes) != r["successes"]:
                    wrong.append(f"{part}: {name} {c}, count and episodes disagree")
    allowed = {f: {c for file, _, cs in PLANNED.values() if file == f for c in cs} for f in d["scores"]}
    wrong += [f"{f}.json: unplanned condition {name} {c}" for f, s in d["scores"].items() for name in s for c in s[name] if c not in allowed[f]]
    for p, conditions in d["measured"].items():
        if set(conditions) != set(FOLLOW_UP):
            wrong.append(f"follow-up: {p} does not have the five planned cases")
        for c, r in conditions.items():
            n["follow-up"] += len(r["success"])
            if r["seeds"] != list(range(320000, 320050)) or any(r["error"]):
                wrong.append(f"follow-up: {p} {c}, wrong layouts or an error")
    if len(d["measured"]) != 34:
        wrong.append("follow-up: not 34 programs")
    for r in d["index"].values():
        f = data / "controllers" / f"{r['run']}.py"
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != r["sha256"]:
            wrong.append(f"program {r['run']} is not the submitted one")
    locked = set(re.findall(r"\b[0-9a-f]{64}\b", (data / "locks" / "intervention_lock_3_programs.txt").read_text(encoding="utf-8")))
    changed = sorted((data / "correction_off" / "controllers").glob("*.py"))
    wrong += [f"follow-up program {f.name} is not the locked one" for f in changed if hashlib.sha256(f.read_bytes()).hexdigest() not in locked]
    if len(changed) != 68:
        wrong.append("follow-up: not 68 program files")
    return wrong, n


def reproduced(d):
    """Later runs against the scores: label -> [equal, compared]. Equal means the same outcome and the same duration."""
    study, out = d["scores"]["study"], {}
    run = lambda p, c: study[d["index"][p]["run"]][c]["episodes"]  # noqa: E731
    pairs = [((r["outcome"][i], r["time"][i]), (e["outcome"], e["time"])) for p, cs in d["measured"].items()
             for case, c in (("original healthy", "nominal"), ("original soft", "weak_elbow")) for r in [cs[case]] for i, e in enumerate(run(p, c))]
    out["original programs in the follow-up, against the main scoring"] = [sum(a == b for a, b in pairs), len(pairs)]
    pairs = []
    for x in d["p29"]:
        i = x["seed"] - 320000
        if x["version"] == "original":
            e = run("p29", SAME_FAULT[x["condition"]])[i]
            before = e["outcome"], e["time"]
        else:
            r = d["measured"]["p29"]["off " + x["condition"].replace("shoulder", "wrong shoulder")]
            before = r["outcome"][i], r["time"][i]
        pairs.append(((x["outcome"], x["time"]), before))
    out["recorded runs of p29, against the scoring and the follow-up"] = [sum(a == b for a, b in pairs), len(pairs)]
    return out


def exceptions(d):
    """Every recorded error with the result of its retry. A retry that nothing asked for is an error too."""
    recorded = {}
    for part, (file, _, conditions) in PLANNED.items():
        for name, scores in d["scores"][file].items():
            for c in conditions:
                for e in scores.get(c, {}).get("episodes", []):
                    if e["outcome"] in ERRORS:
                        recorded[part, name, c, e["seed"]] = e
    retried = {(r["source"].replace("rerun_", ""), r["program"], r["condition"], r["seed"]): r["result"] for r in d["retries"]}
    rows = [{"key": k, "first": e, "retry": retried.get(k)} for k, e in sorted(recorded.items())]
    return rows, sorted(set(retried) - set(recorded))


def came_back(measured):
    """Share of the success lost to the soft elbow that returns with the correction off, in two ways, in %."""
    rate = lambda case: 100 * sum(sum(m[case]["success"]) for m in measured.values()) / (50 * len(measured))  # noqa: E731
    h0, s0, h1, s1 = (rate(c) for c in FOLLOW_UP[:4])
    return {"raw": 100 * (s1 - s0) / (h0 - s0), "healthy-adjusted": 100 * ((s1 - s0) - (h1 - h0)) / (h0 - s0)}


def report(d, data=DATA):
    wrong, n = structure(d, data)
    print("1. STRUCTURE")
    for part, count in n.items():
        print(f"   {part:10} {count:6,} episodes")
    print("   60 submitted programs and 68 follow-up programs match their checksums" if not any("program" in w for w in wrong) else "   programs: see below")
    print(*(f"   WRONG: {w}" for w in wrong[:20]), sep="\n", end="\n" if wrong else "")

    print("\n2. REPRODUCED (same outcome and same duration)")
    repeated = reproduced(d)
    for label, (same, total) in repeated.items():
        print(f"   {same:,} of {total:,}  {label}")
    print("   Not checkable here: 21,255 episodes were also compared with the void first scoring, which is not published.")

    print("\n3. EXCEPTIONS (episodes that ended with an error; they count as failures)")
    rows, stray = exceptions(d)
    for r in rows:
        part, name, c, seed = r["key"]
        first = "over the 60 s time limit" if "wall-clock" in (r["first"]["error"] or "") else r["first"]["outcome"]
        again = "NOT RUN AGAIN" if r["retry"] is None else "over the limit again" if "wall-clock" in (r["retry"]["error"] or "") else \
            "solved" if r["retry"]["outcome"] == "success" else f"finished without success ({r['retry']['outcome']})"
        print(f"   {part:9} {name} {c} {seed}: {first} -> {again}")
    open_cases = [r for r in rows if r["retry"] is None]
    solved = [r for r in rows if r["retry"] and r["retry"]["outcome"] == "success"]
    if stray:
        print("   WRONG: retries of episodes that had no error:", stray)

    print("\n4. HOW MUCH SUCCESS CAME BACK with the correction off (34 programs, soft elbow)")
    share = came_back(d["measured"])
    print(f"   raw               {share['raw']:.2f}%  gain with the soft elbow / loss to the soft elbow (evaluate_fix.py prints 54%)")
    print(f"   healthy-adjusted  {share['healthy-adjusted']:.2f}%  the same, minus the small gain on the healthy robot (recheck.py; its 95% interval is 40% to 66%)")

    good = [not wrong, all(a == b for a, b in repeated.values()), not open_cases and not stray and not solved]
    print("\nRESULT")
    print(f"   structure:   {'complete' if good[0] else f'{len(wrong)} PROBLEMS'}")
    print(f"   reproduced:  {'all compared runs are equal' if good[1] else 'DIFFERENCES FOUND'}")
    print(f"   exceptions:  {len(rows)} recorded, {len(rows) - len(open_cases)} run again, {len(solved)} of them solved, {len(open_cases)} open"
          + ("; no score changes" if good[2] else "; NEEDS A LOOK"))
    return 0 if all(good) else 1


if __name__ == "__main__":
    sys.exit(report(load()))
