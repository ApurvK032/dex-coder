"""The analysis on made-up scores with a known answer."""

import importlib.util
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pytest

from dexcoder.exam_faults import EXAM_FAULTS
from dexcoder.faults import PRACTICE_FAULTS

spec = importlib.util.spec_from_file_location("analysis", Path(__file__).parents[1] / "scripts" / "fault_study" / "analyze_fragility.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def made_up(path, gain: dict, seed: int, blocks=20, faults=tuple(EXAM_FAULTS), first=320000):
    rng = random.Random(seed)
    scores = {}
    for b in range(1, blocks + 1):
        kind = ("sort", "stack")[(b - 1) % 2]
        for arm in A.ARMS:
            base = rng.gauss(0.55, 0.1)
            cells = {}
            for c in ("nominal", *PRACTICE_FAULTS, *EXAM_FAULTS):
                p = min(0.99, max(0.01, base + (0.35 if c == "nominal" else 0) + (gain.get(arm, 0) if c in faults else 0)))
                hits = "".join("1" if rng.random() < p else "0" for _ in range(50))
                cells[c] = {"successes": hits.count("1"), "n": 50, "per_layout": hits,
                            "episodes": [{"outcome": "success" if h == "1" else "timeout", "first_lift_s": None, "where": "on the table"} for h in hits]}
            scores[f"frag_sonnet_{kind}_{arm}_b{b:02d}"] = cells
    path.write_text(json.dumps({"layouts": [first, 50], "scores": scores}))
    return A.load(path)


def test_swap_test_matches_brute_force():
    d = np.array([0.3, -0.1, 0.2, 0.05, 0.4, -0.2])
    brute = np.mean([abs(np.dot(s, d)) >= abs(d.sum()) - 1e-9 for s in itertools.product((1, -1), repeat=len(d))])
    assert A.swap_p(d, None) == pytest.approx(brute)
    assert A.swap_p(np.full(20, 0.1), None) == pytest.approx(2 / 2**20)


def test_holm():
    assert A.holm([0.03, 0.01]) == pytest.approx([0.03, 0.02])
    assert A.holm([0.04, 0.03]) == pytest.approx([0.06, 0.06])


def test_finds_a_planted_gain_and_stays_quiet_without_one(tmp_path):
    rng = np.random.default_rng(0)
    rows = made_up(tmp_path / "a.json", {"chaos": 0.2}, 1)
    res = A.compare(rows, "chaos", "warned", "exam", rng)
    assert res["p"] < 0.01 and 0.1 < res["difference"] < 0.3 and res["blocks"] == 20
    ps = [A.compare(made_up(tmp_path / "b.json", {}, s), "chaos", "warned", "exam", rng)["p"] for s in range(100, 160)]
    assert np.mean(np.array(ps) < 0.05) <= 0.15


def test_finger_only_gain_does_not_allow_a_wider_claim(tmp_path):
    rows = made_up(tmp_path / "a.json", {"chaos": 0.375}, 2, faults=A.SUMMARIES["finger transfer"])
    rng = np.random.default_rng(0)
    assert A.compare(rows, "chaos", "warned", "exam", rng)["p"] < 0.05
    assert A.compare(rows, "chaos", "warned", "finger transfer", rng)["ci95"][0] > 0.2
    assert A.compare(rows, "chaos", "warned", "non-finger", rng)["ci95"][0] < 0.05


def test_warning_helps_but_the_tool_adds_nothing(tmp_path, capsys, monkeypatch):
    made_up(tmp_path / "a.json", {"warned": 0.2, "chaos": 0.2}, 5)
    made_up(tmp_path / "s.json", {"warned": 0.2, "chaos": 0.2}, 6, first=330000)
    monkeypatch.setattr("sys.argv", ["analyze", str(tmp_path / "a.json"), "--selection", str(tmp_path / "s.json")])
    assert A.main() == 0
    out = capsys.readouterr().out
    main_part = out.split("MEAN SUCCESS")[0]
    verdict = {pair: line.rstrip().endswith("*") for line in main_part.splitlines() for pair in ("chaos vs warned", "chaos vs normal", "warned vs normal") if pair in line}
    assert verdict == {"chaos vs warned": False, "chaos vs normal": True, "warned vs normal": True}


def test_unfinished_blocks_are_left_out(tmp_path):
    rows = [r for r in made_up(tmp_path / "a.json", {}, 3) if r["name"] not in ("frag_sonnet_sort_chaos_b19", "frag_sonnet_stack_warned_b20")]
    rng = np.random.default_rng(0)
    assert [A.compare(rows, "chaos", b, "exam", rng)["blocks"] for b in ("warned", "normal")] == [18, 19]


def test_survival_and_failure_stage():
    row = {"scores": {"nominal": {"per_layout": "1101"}, "slippery": {"per_layout": "1011"}}}
    assert A.survival(row, "slippery") == (2, 3)
    assert A.stage({"outcome": "timeout", "first_lift_s": None, "where": "on the table"}) == "never lifted"
    assert A.stage({"outcome": "dropped", "first_lift_s": 3.0, "where": "off the table"}) == "lifted, ended on or off the table"
    assert A.stage({"outcome": "timeout", "first_lift_s": 3.0, "where": "in the left bin"}) == "moved, not finished"
    assert A.stage({"outcome": "controller_error", "first_lift_s": 3.0, "where": "on the table"}) == "controller error"
    assert A.stage({"outcome": "sandbox_error", "first_lift_s": None, "where": "on the table"}) == "scoring error"


def cells(wins: dict) -> dict:
    out = {}
    for c in ("nominal", *PRACTICE_FAULTS, *EXAM_FAULTS):
        h = "1" * wins.get(c, 25) + "0" * (50 - wins.get(c, 25))
        out[c] = {"successes": h.count("1"), "n": 50, "per_layout": h, "episodes": []}
    return out


def test_the_claim_uses_the_printed_interval(tmp_path, capsys, monkeypatch):
    """The outside reviewer's example: the first locked version printed +0.1 to +5.1 and then said NOT allowed."""
    scores = {}
    for b in range(1, 21):
        kind = "sort" if b % 2 else "stack"
        slip = (9 if b == 1 else -6) if kind == "sort" else (24 if b <= 10 else 0)
        for arm in A.ARMS:
            scores[f"frag_sonnet_{kind}_{arm}_b{b:02d}"] = cells({"slippery": 25 + slip} if arm == "chaos" else {})
    (tmp_path / "d.json").write_text(json.dumps({"layouts": [320000, 50], "scores": scores}))
    monkeypatch.setattr("sys.argv", ["analyze", str(tmp_path / "d.json")])
    A.main()
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if "chaos vs warned, non-finger" in x)
    assert "interval +0.1 to +5.1" in line and "is allowed for chaos vs warned" in out


def test_equal_selection_scores_tie(tmp_path):
    def row(name, kind, healthy, practice, exam):
        scores = {"nominal": {"successes": healthy}, **{f: {"successes": practice} for f in PRACTICE_FAULTS}}
        return {"name": name + kind, "kind": kind, "arm": "normal", "healthy": healthy / 50, "practice": practice / 50, "exam": exam, "scores": scores}

    rows = [row(n, k, h, p, e) for n, h, p, e in (("a", 46, 35, 0.0), ("b", 45, 36, 1.0)) for k in ("sort", "stack")]
    assert A.selection_baseline(rows, rows, 2, "both") == pytest.approx(0.5)  # 3 x 46 + 105 = 3 x 45 + 108
    assert A.selection_baseline(rows, rows, 2, "healthy") == 0.0 and A.selection_baseline(rows, rows, 2, "practice") == 1.0


def test_wrong_files_are_refused(tmp_path, monkeypatch):
    rows = made_up(tmp_path / "a.json", {}, 8)
    with pytest.raises(ValueError, match="share one block"):
        A.compare([*rows, {**rows[0], "name": "again"}], rows[0]["arm"], "warned" if rows[0]["arm"] != "warned" else "normal", "exam", np.random.default_rng(0))
    monkeypatch.setattr("sys.argv", ["analyze", str(tmp_path / "a.json"), "--selection", str(tmp_path / "a.json")])
    with pytest.raises(SystemExit, match="same layouts"):
        A.main()
