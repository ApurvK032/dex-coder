"""The scoring checks and the analysis, on made-up scores with known answers and planted mistakes."""

import copy
import importlib.util
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from dexcoder.exam_faults import EXAM_FAULTS

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "fault_study"


def script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECK, ANALYSIS = script("check_scoring"), script("analyze_fragility")

def cell(wins, first=320000):
    eps = [{"seed": first + i, "outcome": "success" if w else "timeout", "time": 10.0 + i, "first_lift_s": 3.0, "max_lift_cm": 9.0,
            "moved_cm": 20.0, "where": "in the left bin", "closest_m": 0.01, "error": None} for i, w in enumerate(wins)]
    n = sum(map(bool, wins))
    return {"successes": n, "n": len(eps), "outcomes": {"success": n, "timeout": len(eps) - n}, "per_layout": "".join(str(int(w)) for w in wins), "episodes": eps}


def study(rng, rates=None, kind="main"):
    layouts, conditions = CHECK.KINDS[kind]
    scores = {}
    for b, arm in product(range(1, 21), ("normal", "warned", "chaos")):
        name = f"frag_sonnet_{'sort' if b % 2 else 'stack'}_{arm}_b{b:02d}"
        scores[name] = {c: cell(rng.random(50) < (rates or {}).get(arm, 0.6), layouts[0]) for c in conditions}
    return {"layouts": list(layouts), "controllers": {}, "scores": scores}


def run(monkeypatch, capsys, tmp_path, new, old=None, kind="main"):
    """Exit code and printed text."""
    (tmp_path / "new.json").write_text(json.dumps(new))
    args = ["check", str(tmp_path / "new.json"), "--kind", kind, "--rerun", str(tmp_path / "rerun.json")]
    if old is not None:
        (tmp_path / "old.json").write_text(json.dumps(old))
        args += ["--void", str(tmp_path / "old.json")]
    monkeypatch.setattr(sys, "argv", args)
    return CHECK.main(), capsys.readouterr().out


@pytest.mark.parametrize("kind, episodes", [("main", 27000), ("selection", 12000), ("extra", 9000)])
def test_clean_scores_pass(monkeypatch, capsys, tmp_path, kind, episodes):
    d = study(np.random.default_rng(1), kind=kind)
    code, out = run(monkeypatch, capsys, tmp_path, d, d, kind)
    assert code == 0 and f"episodes {episodes} (planned {episodes})" in out and "PROBLEMS: 0" in out
    assert f"compared in total {episodes}" in out and "different episodes 0" in out
    assert kind != "main" or "healthy + exam 18000 (planned 18000)" in out


def plant(d, mistake):
    p, s = "frag_sonnet_sort_chaos_b03", d["scores"]
    if mistake == "missing fault":
        del s[p]["slippery"]
    elif mistake == "missing program":
        del s[p]
    elif mistake == "one program twice, totals right":
        s["frag_sonnet_stack_chaos_b02_r2"] = s.pop("frag_sonnet_sort_chaos_b01")
    elif mistake == "program under the wrong task":
        s["frag_sonnet_stack_chaos_b03"] = s.pop(p)
    elif mistake == "repeated layout":
        s[p]["slippery"]["episodes"][7]["seed"] = 320006
    elif mistake == "wrong count":
        s[p]["slippery"]["successes"] += 1
    elif mistake == "wrong outcome names":
        s[p]["slippery"]["outcomes"] = {"dropped": 50}
    elif mistake == "no episode records":
        del s[p]["slippery"]["episodes"]
    elif mistake == "selection layouts in the exam file":
        d["layouts"] = [330000, 50]
        for conds in s.values():
            for r in conds.values():
                for e in r["episodes"]:
                    e["seed"] += 10000


@pytest.mark.parametrize("mistake", ["missing fault", "missing program", "one program twice, totals right", "program under the wrong task", "repeated layout",
                                     "wrong count", "wrong outcome names", "no episode records", "selection layouts in the exam file"])
def test_planted_mistakes_are_caught(monkeypatch, capsys, tmp_path, mistake):
    d = study(np.random.default_rng(2))
    plant(d, mistake)
    code, out = run(monkeypatch, capsys, tmp_path, d)
    assert code == 1 and "PROBLEMS: 0" not in out


@pytest.mark.parametrize("mistake", ["one program missing", "empty"])
def test_an_incomplete_first_scoring_is_caught(monkeypatch, capsys, tmp_path, mistake):
    new = study(np.random.default_rng(6))
    old = copy.deepcopy(new)
    if mistake == "empty":
        old["scores"] = {}
    else:
        del old["scores"]["frag_sonnet_sort_chaos_b03"]
    assert run(monkeypatch, capsys, tmp_path, new, old)[0] == 1


def test_a_changed_episode_and_a_repaired_error_are_seen(monkeypatch, capsys, tmp_path):
    new = study(np.random.default_rng(3), {"normal": 1.0, "warned": 1.0, "chaos": 1.0})
    old = copy.deepcopy(new)
    old["scores"]["frag_sonnet_sort_chaos_b03"]["slippery"]["episodes"][4]["outcome"] = "dropped"
    old["scores"]["frag_sonnet_sort_warned_b03"]["slippery"]["episodes"][4]["outcome"] = "controller_error"
    code, out = run(monkeypatch, capsys, tmp_path, new, old)
    assert code == 0 and "8999 of 9000 exactly the same" in out and "8999 of 8999 exactly the same" in out
    assert "different episodes 1, of which with another outcome 1" in out and "'warned runs now': 1" in out


WORKER = 'File "/x/src/dexcoder/worker.py", line 1, in run_episode\n'


def test_error_origin():
    ours = WORKER + '  File "/x/src/dexcoder/robot_api.py", line 2\nmujoco.FatalError: no memory'
    theirs = WORKER + '  File "/x/runs/a/controller.py", line 2\n  File "/x/src/dexcoder/robot_api.py", line 3\nValueError: 3'
    seven = WORKER + '  File "/x/src/dexcoder/faults.py", line 57, in step\nValueError: expected 8 finite values, got [0. 0. 0. 0. 0. 0. 0.]'
    none = WORKER + "TypeError: float() argument must be a string or a real number, not 'NoneType'"
    assert CHECK.origin(ours) == "our code" and CHECK.origin(theirs) == "controller"
    assert CHECK.origin(seven) == CHECK.origin(none) == "controller, invalid action"
    assert CHECK.origin(("." * 900 + ours)[-600:]) == "unclear, text cut"
    assert CHECK.origin("episode stopped: the controller used more than 60 s of wall-clock time") == "time limit"
    assert CHECK.origin("worker timed out") == "time limit"
    assert CHECK.origin("the worker process ended without results (crash, memory limit or os.exit?).\n") == "process died"


def test_only_errors_that_are_not_the_controllers_are_run_again(monkeypatch, capsys, tmp_path):
    d = study(np.random.default_rng(7), {"normal": 1.0, "warned": 1.0, "chaos": 1.0})
    r = d["scores"]["frag_sonnet_sort_chaos_b03"]["slippery"]
    for i, text in ((3, WORKER + '  File "/x/runs/a/controller.py", line 2\nKeyError: 1'), (9, "worker timed out")):
        r["episodes"][i].update(outcome="controller_error", error=text)
    wins = "".join("0" if i in (3, 9) else "1" for i in range(50))
    r.update(successes=48, per_layout=wins, outcomes={"success": 48, "controller_error": 2})
    assert run(monkeypatch, capsys, tmp_path, d)[0] == 0
    assert [e["seed"] for e in json.loads((tmp_path / "rerun.json").read_text())] == [320009]


def test_analysis_agrees_with_a_second_implementation(tmp_path):
    d = study(np.random.default_rng(4), {"normal": 0.5, "warned": 0.55, "chaos": 0.62})
    (tmp_path / "s.json").write_text(json.dumps(d))
    rows = ANALYSIS.load(tmp_path / "s.json")
    exam = {n: sum(e["outcome"] == "success" for f in EXAM_FAULTS for e in s[f]["episodes"]) / 250 for n, s in d["scores"].items()}
    ps = []
    for arm, base in ANALYSIS.MAIN:
        kinds = [("sort" if b % 2 else "stack", b) for b in range(1, 21)]
        diff = np.array([exam[f"frag_sonnet_{k}_{arm}_b{b:02d}"] - exam[f"frag_sonnet_{k}_{base}_b{b:02d}"] for k, b in kinds])
        got = ANALYSIS.compare(rows, arm, base, "exam", np.random.default_rng(0))
        assert got["blocks"] == 20 and got["difference"] == pytest.approx(diff.mean())
        bits = (np.arange(2**20)[:, None] >> np.arange(20)) & 1
        p = np.mean(np.abs((2.0 * bits - 1) @ diff) >= abs(diff.sum()) - 1e-9)
        assert got["p"] == pytest.approx(p)
        ps.append(p)
    order = sorted(ps)
    by_hand = {order[0]: 3 * order[0], order[1]: max(3 * order[0], 2 * order[1]), order[2]: max(3 * order[0], 2 * order[1], order[2])}
    assert ANALYSIS.holm(ps) == pytest.approx([min(1, by_hand[p]) for p in ps])


def test_false_alarms_stay_near_five_percent():
    rng = np.random.default_rng(5)
    alarms = 0
    for _ in range(400):
        x = rng.normal(0, 0.13, (12, 3))  # 12 blocks keep this quick; no real difference between groups
        ps = [ANALYSIS.swap_p(x[:, i] - x[:, j], rng) for i, j in ((2, 1), (2, 0), (1, 0))]
        alarms += min(ANALYSIS.holm(ps)) < 0.05
    assert alarms / 400 < 0.08
