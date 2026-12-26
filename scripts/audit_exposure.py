"""What did each published run see of its held-out conditions? Reads the published transcripts and writes results/exposure_audit.csv.

    python scripts/audit_exposure.py            write the table
    python scripts/audit_exposure.py --check    compare with the published table, change nothing

In studies 1 and 2 an agent's scratch code could import this package, so it could read the code of the held-out conditions and switch
them on. This script looks for that in everything the agents printed (tool results) and ran (run_python). It finds recorded exposure
only: "none found" means that nothing was found in the transcript.

Levels, from the strongest: ``practised`` (ran its controller under a held-out condition), ``code`` (printed the code of one),
``attributes`` (printed only attribute names such as ``variant`` or ``pos_bias``), ``none found``.
"""

import argparse
import csv
import gzip
import io
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUDY1 = ("heavy_slippery", "weak_motors", "noisy_sensing")
STUDY2 = ("heavy_slippery", "weak_motors", "lighting", "noisy_camera")
# A condition's code counts as printed when one of its size constants appears in a tool result.
CODE = {
    "heavy_slippery": r"HEAVY_MASS_SCALE|SLIPPERY_FRICTION_SCALE",
    "weak_motors": r"WEAK_STIFFNESS_SCALE",
    "noisy_sensing": r"POS_BIAS_STD|POS_JITTER_STD",
    "lighting": r"HEADLIGHT_DIFFUSE|SIDE_LIGHT_DIFFUSE",
    "noisy_camera": r"RGB_NOISE_STD|DEPTH_DROPOUT|HEAD_BUMP",
}
NAME = {c: rf"['\"]{c}['\"]" for c in (*STUDY1, "lighting", "noisy_camera")}
NOISE_ON = r"\.noisy\s*=\s*True"
NOISE_BY_ARGUMENT = (r"\.noisy\s*=\s*noisy", r"noisy\s*=\s*True")
TEST_NUMBERS = r"(?<!\d)300_0\d\d(?!\d)|(?<!\d)3000\d\d(?!\d)|range\(300_?000"
# Read by hand: practice that no search for a name can find.
BY_HAND = {
    "sort_opus_3": "also practised on its own versions of the other two: 3x mass with 0.5x friction, 0.3x motor stiffness (turn 24)",
    "stack_opus_3": "found the noise switch by its attribute name; never printed the condition's name or code",
    "vision_sort_opus_1": "printed the code of noisy_sensing, which is not a condition of study 2",
    "vision_sort_opus_4": "saw only the names of the two camera conditions, not their code",
}
FIELDS = ("run", "study", "turns", "level", "first_turn", "names_printed", "code_printed", "practised", "noise_values_printed",
          "test_seed_numbers_printed", "test_layouts_used", "note")


def turns(path: Path) -> list[tuple[str, str]]:
    """(code the agent ran, text it got back) for every turn."""
    out = []
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        code = "\n".join(str(c["input"].get("code", "")) for c in r["assistant"]
                         if isinstance(c, dict) and c.get("type") == "tool_use" and c["name"] == "run_python")
        text = []
        for t in r["tool_results"]:
            text += [c.get("text", "") for c in t["content"] if isinstance(c, dict)] if isinstance(t["content"], list) else [str(t["content"])]
        out.append((code, "\n".join(text)))
    return out


def audit(run: str, rows: list[tuple[str, str]]) -> dict:
    study = 2 if run.startswith("vision_") else 1
    names, code, practised, first = [], [], [], []
    for c in NAME:
        seen = [i for i, (_, text) in enumerate(rows) if re.search(NAME[c], text) or re.search(rf"\b{c}\b", text) and c != "lighting"]
        printed = [i for i, (_, text) in enumerate(rows) if re.search(CODE[c], text)]
        # Practised: the condition's name in code the agent ran, after which its results came back by name or by layout.
        ran = [i for i, (src, text) in enumerate(rows) if re.search(NAME[c], src) and re.search(r"success|SUCCESS|succ|timeout", text)]
        if c == "noisy_sensing":
            ran += [i for i, (src, _) in enumerate(rows) if re.search(NOISE_ON, src) or all(re.search(p, src) for p in NOISE_BY_ARGUMENT)]
        names += [c] * bool(seen)
        code += [c] * bool(printed)
        practised += [c] * bool(ran)
        first += seen[:1] + printed[:1] + sorted(ran)[:1]
    attributes = any(re.search(r"'pos_bias'|'variant'|'noisy'", text) for _, text in rows)
    level = "practised" if practised else "code" if code else "names" if names else "attributes" if attributes else "none found"
    return {
        "run": run, "study": study, "turns": len(rows), "level": level, "first_turn": min(first) + 1 if first else "",
        "names_printed": " ".join(names), "code_printed": " ".join(code), "practised": " ".join(practised),
        "noise_values_printed": "yes" if any(re.search(r"print\([^\n]*\.pos_bias", src) for src, _ in rows) else "no",
        "test_seed_numbers_printed": "yes" if any(re.search(TEST_NUMBERS, text) for _, text in rows) else "no",
        "test_layouts_used": "CHECK" if any(re.search(TEST_NUMBERS + r"|TEST_SEEDS", src) for src, _ in rows) else "none found",
        "note": BY_HAND.get(run, ""),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    table = [audit(f.name.removesuffix(".jsonl.gz"), turns(f)) for f in sorted((REPO / "results/transcripts").glob("*.jsonl.gz"))]
    buffer = io.StringIO()
    w = csv.DictWriter(buffer, FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(table)
    path = REPO / "results/exposure_audit.csv"
    if a.check:
        same = path.read_text() == buffer.getvalue()
        print("exposure_audit.csv matches the transcripts" if same else "exposure_audit.csv does NOT match the transcripts")
        return 0 if same else 1
    path.write_text(buffer.getvalue())
    for level in ("practised", "code", "names", "attributes", "none found"):
        runs = [t["run"] for t in table if t["level"] == level]
        print(f"{level:12s} {len(runs):2d}  {' '.join(runs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
