"""The published files of the fault study belong together: programs, tables, full scores, prompts and links."""

import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

from dexcoder.prompts import system_prompt
from dexcoder.tasks import TIME_LIMIT_S

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "results/robustness"


def table(name: str) -> list[dict]:
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text())


def test_programs_are_the_submitted_ones():
    index, key = table("controllers/index.csv"), load("prediction/key.json")
    assert len(index) == 60 and {r["run"] for r in index} == {f.stem for f in (DATA / "controllers").glob("*.py")}
    for r in index:
        sha = hashlib.sha256((DATA / "controllers" / f"{r['run']}.py").read_bytes()).hexdigest()
        assert sha == r["sha256"] == key[r["controller"]]["sha256"] and key[r["controller"]]["program"] == r["run"]


def test_every_program_has_its_run():
    names = {r["run"] for r in table("controllers/index.csv")}
    assert names == {f.stem for f in (DATA / "runs").glob("*.json")} == {f.name.split(".")[0] for f in (DATA / "transcripts").glob("*.jsonl.gz")}


def test_short_table_matches_the_full_scores():
    run = {r["controller"]: r["run"] for r in table("controllers/index.csv")}
    study, elbow = load("scores/study.json")["scores"], load("scores/elbow.json")["scores"]
    for r in table("controllers.csv"):
        full = {**study[run[r["controller"]]], **elbow[run[r["controller"]]]}
        names = {"healthy": "nominal", "soft_elbow": "weak_elbow"}
        columns = [c for c in r if c not in ("controller", "task", "group", "block", "calibration", "layouts_per_condition")]
        assert len(columns) == len(full) == 13
        assert all(int(r[c]) == full[names.get(c, c)]["successes"] for c in columns), r["controller"]


def test_paired_table_matches_the_follow_up():
    measured = load("correction_off/measured.json")
    rows = table("correction.csv")
    assert len(rows) == 34 * 50
    for r in rows:
        m, i = measured[r["controller"]], int(r["layout"]) - 320000
        for column, name in (("soft_on", "original soft"), ("soft_off", "off soft"), ("healthy_on", "original healthy"),
                             ("healthy_off", "off healthy"), ("shoulder_off", "off wrong shoulder")):
            assert int(r[column]) == m[name]["success"][i]


def test_prompts_are_the_ones_the_agents_got():
    for f in (DATA / "runs").glob("*.json"):
        c = json.loads(f.read_text())["config"]
        now = system_prompt(c["kind"], c["max_turns"], c["max_usd"], TIME_LIMIT_S[c["kind"]], c["mode"], c["arm"])
        assert now == (DATA / "transcripts" / f"{f.stem}.system_prompt.txt").read_text(), f.stem


def test_no_personal_paths():
    for f in DATA.rglob("*"):
        if f.is_file() and f.suffix != ".npz":
            text = gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()
            assert not re.search(r"/home/\w|/Users/\w|sk-ant-", text), f


def test_links_lead_somewhere():
    pages = [*(REPO / "docs").glob("*.md"), *DATA.rglob("README.md"), REPO / "scripts/fault_study/README.md"]
    for page in pages:
        for link in re.findall(r"\]\(([^)#\s]+)[^)]*\)", page.read_text()):
            assert link.startswith("http") or (page.parent / link).exists(), f"{page.relative_to(REPO)}: {link}"
