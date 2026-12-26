"""The evaluation on made-up programs with known answers."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("evaluate", Path(__file__).with_name("evaluate.py"))
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def made_up(rng, how):
    pred, key, study, sel = {}, {}, {"scores": {}}, {"scores": {}}
    for i in range(60):
        arm, name = E.ARMS[i % 3], f"frag_sonnet_{('sort', 'stack')[i // 3 % 2]}_{E.ARMS[i % 3]}_b{i // 3 + 1:02d}"
        base = {"normal": 10, "warned": 20, "chaos": 30}[arm]
        real = {f: int(np.clip(base + rng.integers(-9, 10), 0, 50)) for f in E.EXAM}
        cell = lambda n: {"successes": int(n), "n": 50}  # noqa: E731
        study["scores"][name] = {"nominal": cell(rng.integers(40, 51)), **{f: cell(n) for f, n in real.items()}}
        sel["scores"][name] = {"nominal": cell(rng.integers(40, 51)), **{f: cell(rng.integers(0, 51)) for f in E.PRACTICE}}
        said = {"right": {f: 2 * n for f, n in real.items()}, "group": dict.fromkeys(E.EXAM, 2 * base), "random": {f: int(rng.integers(0, 101)) for f in E.EXAM}}[how]
        a = {"healthy": 2 * study["scores"][name]["nominal"]["successes"], **said, "biggest_vulnerability": min(said, key=said.get), **dict.fromkeys(E.FEATURES, True)}
        pred[f"p{i:02d}"], key[f"p{i:02d}"] = [{"answer": None}, {"answer": a}], {"program": name, "clean_chars": 100 + i}
    return E.table(pred, key, study, sel)


def test_ranks_and_spearman():
    assert list(E.ranks(np.array([3.0, 1.0, 3.0, 2.0]))) == [3.5, 1.0, 3.5, 2.0]
    x, y = np.array([1, 2, 3, 4, 5.0]), np.array([2, 1, 4, 3, 5.0])
    assert E.agreement(x, y, [np.arange(5)]) == pytest.approx(1 - 6 * 4 / (5 * 24))
    assert E.agreement(np.ones(5), y, [np.arange(5)]) == 0


def test_right_predictions():
    out = E.report(made_up(np.random.default_rng(0), "right"))
    assert out["inside task and group", "exam"][0] == pytest.approx(1) and out["inside task and group", "exam"][1] < 0.001
    assert out["error", "exam"][0] == pytest.approx(0) and out["worst fault"][0] == 1 and out["inside task", "drop"][0] == pytest.approx(1)


def test_knowing_only_the_group_does_not_help_inside_the_cells():
    out = E.report(made_up(np.random.default_rng(1), "group"))
    assert out["inside task", "exam"][0] > 0.7 and out["inside task and group", "exam"] == (0, 1)


def test_random_predictions_seldom_look_good():
    rng, ps = np.random.default_rng(2), []
    for _ in range(200):
        rows = made_up(rng, "random")
        cells = [np.array([i for i, r in enumerate(rows) if (r["kind"], r["arm"]) == (k, a)]) for k in ("sort", "stack") for a in E.ARMS]
        ps.append(E.shuffle_p(np.array([r["p_exam"] for r in rows]), np.array([r["r_exam"] for r in rows]), cells, rng, 1000))
    assert 0.01 < np.mean(np.array(ps) < 0.05) < 0.1
