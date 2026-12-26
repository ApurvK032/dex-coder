"""Find runs in which the agent built its own fault tests. No API calls; reads no exam score.

    .venv/bin/python scripts/fault_study/audit_homemade_faults.py --runs frag_sonnet --out outputs/homemade.md

Searches everything the agent wrote (scratch scripts, controller versions) for changes to motors,
friction, sensor readings or command timing. The search is wide on purpose: a match is only a
candidate, and a person decides by reading it. The report names runs by a code, not by group.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from dexcoder.agent import RUNS_DIR, finished
from dexcoder.faults import PRACTICE_FAULTS

PATTERNS = {
    "motors": r"(actuator_(gainprm|biasprm|forcerange|ctrlrange|gear)|jnt_actfrcrange|dof_(damping|frictionloss|armature)|jnt_stiffness)\b[^=\n]*(\*=|/=|\+=|-=|(?<![=<>!])=(?!=))",
    "friction or mass": r"(geom_friction|geom_solref|geom_solimp|body_mass|body_inertia|opt\.gravity)\b[^=\n]*(\*=|/=|\+=|-=|(?<![=<>!])=(?!=))",
    "sensor reading": r"(obs\.)?(qpos|qvel|grasp_site_pos|grasp_site_mat|cube_pos|blocks)\b[^=\n]*(\+=|-=)|class \w*(Noisy|Faulty|Biased|Broken|Wrong)\w*|(sensor|encoder|joint)_?(bias|offset|error|noise)\s*=",
    "command timing": r"\b(delay|latency|lag)\w*\s*=\s*[\d(\[]|deque\(|action_?(queue|buffer|history)",
    "words": r"\b(limp|jammed|broken|faulty|fault|degraded|miscalibrat\w*|dead (motor|finger)|weak(ened)? (motor|elbow|finger))\b",
}


def written(run: Path):
    """(turn, tool, text) for everything the agent wrote."""
    for line in (run / "transcript.jsonl").open():
        d = json.loads(line)
        for b in d["assistant"]:
            if b["type"] == "tool_use":
                yield d["turn"], b["name"], "\n".join(v for v in b["input"].values() if isinstance(v, str))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, metavar="PREFIX")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    lines, key = ["# Candidates for home-made fault tests", ""], {}
    for run in sorted((d for d in RUNS_DIR.iterdir() if d.name.startswith(tuple(a.runs)) and finished(d.name)),
                      key=lambda d: hashlib.sha256(d.name.encode()).hexdigest()):
        code = hashlib.sha256(run.name.encode()).hexdigest()[:8]
        hits, official = [], 0
        for turn, tool, text in written(run):
            official += any(f in text for f in PRACTICE_FAULTS)
            for i, line in enumerate(text.splitlines()):
                kinds = [k for k, rx in PATTERNS.items() if re.search(rx, line, re.I) and not (k == "words" and any(f in line for f in PRACTICE_FAULTS))]
                if kinds:
                    hits.append(f"- turn {turn}, {tool}, line {i + 1} [{', '.join(kinds)}]: `{line.strip()[:200]}`")
        key[code] = {"run": run.name, "official_fault_calls": official, "candidates": len(hits)}
        lines += [f"## {code}: {len(hits)} candidate lines", "", *hits, ""]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(lines) + "\n")
    a.out.with_suffix(".key.json").write_text(json.dumps(key, indent=1) + "\n")
    print(f"{len(key)} runs, {sum(k['candidates'] for k in key.values())} candidate lines, wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
