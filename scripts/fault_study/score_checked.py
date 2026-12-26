"""Score programs like score_faults.py, and make sure that every reused result belongs to the request. No API calls.

    .venv/bin/python scripts/fault_study/score_checked.py --set try --controllers results/robustness/controllers/frag_sonnet_sort_warned_b03.py \\
        --conditions nominal weak_elbow --layouts 320000 5 --workers 4

score_faults.py is the scorer of the study and stays as it was. It skips every result file that exists, so it does not notice
that a program was missing the first time, was changed since, or that the folder holds results of something else. This command
takes the same arguments, runs that scorer, and stops with an explanation

- before scoring, if a program given with --controllers does not exist or two programs have the same name,
- before scoring, if the folder holds a result without a record, of another program version, of other scoring code, or of a
  program or condition that was not asked for,
- after scoring, if the written scores are not exactly what was asked for, or a program changed meanwhile.

The record (SHA-256 of each program and of the scoring code) is outputs/scores/<set>/record.json. Nothing is ever deleted:
after a stop, choose a new --set name or remove the old folder yourself.
"""

import argparse
import hashlib
import json
import re
import sys
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_faults as SF  # noqa: E402

CODE = ("src/dexcoder/*.py", "scripts/fault_study/score_faults.py", "third_party/humanoid-vla/src/**/*.py")
ROOT = Path(__file__).resolve().parents[2]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint() -> str:
    """One checksum for everything that decides a score apart from the program itself."""
    h = hashlib.sha256(f"mujoco {version('mujoco')} numpy {version('numpy')}".encode())
    for f in sorted(f for pattern in CODE for f in ROOT.glob(pattern)):
        h.update(f"{f.relative_to(ROOT)} {sha(f)}\n".encode())
    return h.hexdigest()


def programs(controllers: list[str], runs: list[str]) -> tuple[dict[str, Path], list[str]]:
    """Name -> file, chosen as score_faults.py does, and what is wrong with the request."""
    paths, wrong = {}, []
    for c in map(Path, controllers):
        if not c.is_file():
            wrong.append(f"no such program: {c}")
        if c.stem in paths and paths[c.stem].resolve() != c.resolve():
            wrong.append(f"two programs are called {c.stem}: {paths[c.stem]} and {c}")
        paths[c.stem] = c
    for d in sorted(SF.RUNS_DIR.iterdir()) if runs else []:
        if d.name.startswith(tuple(runs)) and SF.finished(d.name):
            name = re.sub(r"_r\d$", "", d.name)
            if name in paths:
                wrong.append(f"two programs are called {name}: {paths[name]} and {d / 'controller.py'}")
            paths[name] = d / "controller.py"  # may be missing: an agent that finished without a program scores zero
    wrong += [f"a program name must not contain two underscores in a row: {n}" for n in paths if "__" in n]
    return paths, wrong or ([] if paths else ["no programs"])


def wanted_parts(paths: dict[str, Path], conditions: list[str], layouts: list[int]) -> dict[str, dict]:
    """Result file -> the program version that it must belong to (None: the run ended without a program)."""
    return {f"{name}__{c}__{layouts[0]}_{layouts[1]}.json": {"program": sha(p) if p.exists() else None}
            for name, p in paths.items() for c in conditions}


def incompatible(folder: Path, layouts: list[int], wanted: dict, record: dict, code: str) -> list[str]:
    """Why results that are already in the folder must not be used for this request."""
    wrong = []
    for part in sorted(folder.glob(f"*__{layouts[0]}_{layouts[1]}.json")):
        old = record.get(part.name)
        if part.name not in wanted:
            wrong.append(f"{part.name}: a program or condition that was not asked for")
        elif old is None:
            wrong.append(f"{part.name}: no record of the program version behind it")
        elif old["program"] != wanted[part.name]["program"]:
            wrong.append(f"{part.name}: the program " + ("was missing then" if old["program"] is None else "has changed since"))
        elif old["code"] != code:
            wrong.append(f"{part.name}: scored with other scoring code")
    return wrong


def unexpected(result: dict, wanted: dict, layouts: list[int]) -> list[str]:
    """How the written scores differ from the request."""
    seeds, found, wrong = list(range(layouts[0], sum(layouts))), set(), []
    for name, conditions in result["scores"].items():
        for c, r in conditions.items():
            part = f"{name}__{c}__{layouts[0]}_{layouts[1]}.json"
            found.add(part)
            if part not in wanted:
                wrong.append(f"{name} {c}: not asked for")
            elif wanted[part]["program"] is None:
                if r["outcomes"] != {"no_controller": len(seeds)}:
                    wrong.append(f"{name} {c}: scores of a run that ended without a program")
            elif [e["seed"] for e in r.get("episodes", [])] != seeds:
                wrong.append(f"{name} {c}: not exactly the layouts {seeds[0]} to {seeds[-1]}")
    return wrong + [f"{p}: missing" for p in sorted(set(wanted) - found)]


def stop(title: str, wrong: list[str]) -> None:
    more = [f"... and {len(wrong) - 20} more"] if len(wrong) > 20 else []
    raise SystemExit("\n  ".join([title, *wrong[:20], *more]))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True)
    p.add_argument("--controllers", nargs="*", default=[])
    p.add_argument("--runs", nargs="*", default=[], metavar="PREFIX")
    p.add_argument("--conditions", nargs="+", required=True)
    p.add_argument("--layouts", nargs=2, type=int, required=True, metavar=("FIRST", "COUNT"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    paths, wrong = programs(a.controllers, a.runs)
    if wrong:
        stop("NOT SCORED. The request is not clear:", wrong)
    conditions = [c for name in a.conditions for c in SF.GROUPS.get(name, [name])]
    folder = SF.REPO / "outputs" / "scores" / a.set
    note = folder / "record.json"
    record = json.loads(note.read_text()) if note.exists() else {}
    wanted, code = wanted_parts(paths, conditions, a.layouts), fingerprint()
    wrong = incompatible(folder, a.layouts, wanted, record, code)
    if wrong:
        stop(f"NOT SCORED. {folder} holds results that do not belong to this request. Use a new --set name:", wrong)
    reused = sum((folder / part).exists() for part in wanted)
    folder.mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(record | {part: {**w, "code": code} for part, w in wanted.items()}, indent=1) + "\n")

    old = sys.argv
    try:
        sys.argv = ["score_faults.py", *argv]
        SF.main()
    finally:
        sys.argv = old
    if wanted_parts(paths, conditions, a.layouts) != wanted:
        stop("DO NOT USE THESE SCORES. A program changed while it was scored.", [])
    wrong = unexpected(json.loads((folder.parent / f"{a.set}.json").read_text()), wanted, a.layouts)
    if wrong:
        stop("DO NOT USE THESE SCORES. They are not what was asked for:", wrong)
    print(f"checked: {len(paths)} programs x {len(conditions)} conditions x {a.layouts[1]} layouts, {reused} of {len(wanted)} results reused")
    return 0


if __name__ == "__main__":
    sys.exit(main())
