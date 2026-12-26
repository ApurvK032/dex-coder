"""Checks on a finished scoring, before its results are used. Prints no success rate. Exit code 1 if anything is wrong.

    .venv/bin/python scripts/fault_study/check_scoring.py results/robustness/scores/study.json --kind main

1. Complete: exactly the 60 planned programs, every fault, exactly the planned layouts (written here, not read from the file).
2. Repeatable: every episode that ended without an error in the void first scoring gives the same episode again.
3. Remaining errors: each different message, how often, in which group, and whose code raised it. Layouts that the plan
   allows to run once more are written to --rerun.
"""

import argparse
import collections
import json
import re
from pathlib import Path

from dexcoder.exam_faults import EXAM_FAULTS, EXTRA_FAULTS
from dexcoder.faults import PRACTICE_FAULTS

ARMS = ("normal", "warned", "chaos")
PROGRAMS = {f"frag_sonnet_{'sort' if b % 2 else 'stack'}_{arm}_b{b:02d}" for b in range(1, 21) for arm in ARMS}
MAIN = ("nominal", *EXAM_FAULTS)
KINDS = {  # what each scoring must hold: layouts, conditions
    "main": ([320000, 50], (*MAIN, *PRACTICE_FAULTS)),
    "selection": ([330000, 50], ("nominal", *PRACTICE_FAULTS)),
    "extra": ([320000, 50], tuple(EXTRA_FAULTS)),
    "elbow": ([320000, 50], ("unsupported_elbow",)),  # sensitivity check, its own file
}
ERRORS = ("controller_error", "sandbox_error", "integrity_mismatch", "no_controller")
KEPT = 600  # characters of an error text that score_faults.py keeps
SAME = ("outcome", "time", "first_lift_s", "max_lift_cm", "moved_cm", "where", "closest_m")
BAD_ACTION = ("expected 8 finite values", "could not convert", "setting an array element", "inhomogeneous shape", "argument must be")


def group(name: str) -> str:
    return next(g for g in ARMS if g in name.split("_"))


def origin(error: str) -> str:
    """Whose fault an error is. The scorer keeps the end of the text only, so a cut text that does not name
    controller.py proves nothing: such a layout has to be run again to see the whole error."""
    if "wall-clock" in error or "worker timed out" in error:
        return "time limit"
    if "ended without results" in error:
        return "process died"
    files = re.findall(r'File "([^"]+)"', error)
    if any(f.endswith("controller.py") for f in files):
        return "controller"
    last = error.strip().splitlines()[-1] if error.strip() else ""
    if any(t in last for t in BAD_ACTION):  # noticed in our code, after the controller returned a bad action
        return "controller, invalid action"
    if len(error) >= KEPT:
        return "unclear, text cut"
    return "our code" if files else "unknown"


def read(path: str, partial: bool) -> tuple[list, dict]:
    if not partial:
        d = json.loads(Path(path).read_text())
        return d["layouts"], d["scores"]
    scores: dict = {}
    layouts = set()
    for f in sorted(Path(path).glob("*.json")):
        name, cond, lay = f.stem.split("__")
        layouts.add(lay)
        scores.setdefault(name, {})[cond] = json.loads(f.read_text())
    if len(layouts) != 1:
        raise SystemExit(f"expected parts of one layout range, found {sorted(layouts)}")
    return [int(x) for x in layouts.pop().split("_")], scores


def complete(layouts: list, scores: dict, kind: str, partial: bool) -> tuple[list[str], collections.Counter]:
    want_layouts, conditions = KINDS[kind]
    seeds = list(range(want_layouts[0], sum(want_layouts)))
    problems, n = [], collections.Counter()
    if list(layouts) != want_layouts:
        problems.append(f"layouts {layouts}, planned {want_layouts}")
    problems += [f"unplanned program {x}" for x in sorted(set(scores) - PROGRAMS)]
    if not partial:
        problems += [f"missing program {x}" for x in sorted(PROGRAMS - set(scores))]
    allowed = set(conditions) | (set(KINDS["main"][1]) | set(EXTRA_FAULTS) if kind in ("main", "extra") else set())
    for name, conds in scores.items():
        problems += [f"unplanned condition {name} {c}" for c in sorted(set(conds) - allowed)]
        for c in conditions:
            r = conds.get(c)
            if r is None:
                if not partial:
                    problems.append(f"missing {name} {c}")
                continue
            eps = r.get("episodes")
            if eps is None:
                problems.append(f"no episodes in {name} {c}")
                continue
            outcomes = [e["outcome"] for e in eps]
            wins = "".join("1" if o == "success" else "0" for o in outcomes)
            if [e["seed"] for e in eps] != seeds:
                problems.append(f"wrong layouts in {name} {c}")
            if dict(collections.Counter(outcomes)) != {k: v for k, v in r["outcomes"].items() if v} or wins != r["per_layout"] \
                    or wins.count("1") != r["successes"] or r["n"] != len(seeds):
                problems.append(f"counts do not match the episodes in {name} {c}")
            n["all"] += len(eps)
            n["healthy + exam"] += len(eps) if c in MAIN else 0
    return problems, n


def repeatable(scores: dict, void: dict, kind: str, partial: bool) -> list[str]:
    problems, seen, same, diff, again = [], collections.Counter(), collections.Counter(), [], collections.Counter()
    for name in sorted(scores):
        for c in KINDS[kind][1]:
            if c not in scores[name]:
                continue
            if c not in void.get(name, {}):
                problems.append(f"no first scoring to compare with: {name} {c}")
                continue
            g = group(name)
            old_eps, new_eps = void[name][c]["episodes"], scores[name][c].get("episodes", [])
            if [e["seed"] for e in old_eps] != [e["seed"] for e in new_eps]:
                problems.append(f"the two scorings used different layouts: {name} {c}")
                continue
            for old, new in zip(old_eps, new_eps, strict=True):
                if old["outcome"] in ERRORS:
                    again[(g, "error again" if new["outcome"] in ERRORS else "runs now")] += 1
                    continue
                seen[g] += 1
                changed = {k: (old[k], new[k]) for k in SAME if old[k] != new[k]}
                same[g] += not changed
                if changed:
                    diff.append((name, c, old["seed"], changed))
    compared = sum(seen.values()) + sum(again.values())
    planned = len(PROGRAMS) * len(KINDS[kind][1]) * KINDS[kind][0][1]
    if not partial and compared != planned:
        problems.append(f"compared {compared} episodes, planned {planned}")
    for g in seen:
        print(f"  {g:7s} {same[g]} of {seen[g]} exactly the same")
    flips = [x for x in diff if "outcome" in x[3]]
    print(f"  different episodes {len(diff)}, of which with another outcome {len(flips)}")
    for x in (flips + [y for y in diff if y not in flips])[:40]:
        print("   ", *x)
    print(f"  episodes with an error the first time: { {' '.join(k): v for k, v in sorted(again.items())} }")
    print(f"  compared in total {compared} (planned {planned})")
    return problems


def remaining(scores: dict, kind: str) -> list[dict]:
    kinds, rerun = collections.defaultdict(list), []
    for name, conds in scores.items():
        for c in KINDS[kind][1]:
            for e in conds.get(c, {}).get("episodes", []):
                if e["outcome"] in ERRORS:
                    text = e.get("error") or "(no text)"
                    who = "replay differs" if e["outcome"] == "integrity_mismatch" else origin(text)
                    last = re.sub(r"0x[0-9a-f]+|\d+\.\d+|\d+", "#", text.strip().splitlines()[-1])[:160]
                    kinds[(e["outcome"], who, last)].append((name, c, e["seed"], text))
                    if not who.startswith("controller"):
                        rerun.append({"program": name, "condition": c, "seed": e["seed"], "why": who})
    print(f"  {sum(map(len, kinds.values()))} episodes, {len(kinds)} different messages, {len(rerun)} layouts to run once more")
    for (outcome, who, last), xs in sorted(kinds.items(), key=lambda kv: -len(kv[1])):
        print(f"\n  {len(xs)}x {outcome}, caused by: {who} | {dict(collections.Counter(group(x[0]) for x in xs))} | "
              f"{len({x[0] for x in xs})} programs, conditions {dict(collections.Counter(x[1] for x in xs))}")
        print(f"    {last}\n    example: {xs[0][0]} {xs[0][1]} layout {xs[0][2]}")
        print("      " + xs[0][3][-450:].replace("\n", "\n      "))
    return rerun


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("scores")
    p.add_argument("--kind", choices=KINDS, default="main")
    p.add_argument("--void", help="the void first scoring, to compare episode by episode")
    p.add_argument("--rerun", help="write the layouts to run once more to this file")
    p.add_argument("--partial", action="store_true", help="scoring still runs: SCORES is the folder of parts, check only what is there")
    a = p.parse_args()
    layouts, scores = read(a.scores, a.partial)
    problems, n = complete(layouts, scores, a.kind, a.partial)
    planned = len(PROGRAMS) * KINDS[a.kind][0][1]
    print("1. COMPLETE")
    print(f"  programs {len(scores)} (planned {len(PROGRAMS)}), per group {dict(collections.Counter(map(group, scores)))}")
    print(f"  episodes {n['all']} (planned {planned * len(KINDS[a.kind][1])})"
          + (f", of them healthy + exam {n['healthy + exam']} (planned {planned * len(MAIN)})" if a.kind == "main" else ""))
    if a.void:
        print("\n2. REPEATABLE: episodes without an error the first time")
        problems += repeatable(scores, json.loads(Path(a.void).read_text())["scores"], a.kind, a.partial)
    print("\n3. REMAINING ERRORS")
    rerun = remaining(scores, a.kind)
    if a.rerun:
        Path(a.rerun).write_text(json.dumps(rerun, indent=1) + "\n")
    print(f"\nPROBLEMS: {len(problems)}", *problems[:20], sep="\n    ")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
