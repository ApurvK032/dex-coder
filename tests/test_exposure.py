"""The exposure audit matches the published transcripts, and the README and the report say what it says."""

import csv
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAGES = ("README.md", "docs/EARLIER_STUDIES.md")


def rows() -> list[dict]:
    with (REPO / "results/exposure_audit.csv").open() as f:
        return list(csv.DictReader(f))


def test_table_matches_the_transcripts():
    subprocess.run([sys.executable, str(REPO / "scripts/audit_exposure.py"), "--check"], check=True)


def test_every_published_run_is_listed():
    assert {r["run"] for r in rows()} == {f.stem for f in (REPO / "results/runs").glob("*.json")}


def test_written_counts():
    practised = [r for r in rows() if r["practised"]]
    code_only = [r for r in rows() if r["code_printed"] and not r["practised"]]
    front, earlier = (re.sub(r"\s+", " ", (REPO / p).read_text()) for p in PAGES)
    assert f"{len(practised)} of {len(rows())} runs practised on at least one changed condition" in earlier
    assert f"and {len(code_only)} more printed the code of one" in earlier
    assert f"exposure in **{len(practised) + len(code_only)} of {len(rows())}**" in front
    assert f"at least one condition intended to be hidden in {len(practised)} runs" in front
    assert all(r["test_layouts_used"] == "none found" for r in rows())


def test_camera_picture_is_from_a_run_without_exposure():
    shown = {run for p in PAGES for run in re.findall(r"media/(vision_\w+)\.gif", (REPO / p).read_text())}
    assert shown and all(not r["practised"] and not r["code_printed"] for r in rows() if r["run"] in shown)


def test_withdrawn_claims_stay_out():
    text = "".join((REPO / p).read_text() for p in PAGES) + (REPO / "results/SUMMARY.md").read_text() + (REPO / "scripts/report.py").read_text()
    for claim in ("cannot be told apart", "not distinguishable", "Cheat-proof", "it was never shown", "peeking at the simulator is impossible"):
        assert claim not in text


def test_links_lead_somewhere():
    for page in (*PAGES, "results/robustness/README.md"):
        text = (REPO / page).read_text()
        for link in re.findall(r"\]\(([^)#\s]+)[^)]*\)", text) + re.findall(r'src="([^"]+)"', text):
            assert link.startswith("http") or ((REPO / page).parent / link).exists(), f"{page}: {link}"
