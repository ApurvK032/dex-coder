"""Made-up data only."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_fix import report, table  # noqa: E402


def world(kind: str):
    rng = np.random.default_rng(3)
    pred, old, key, real = {}, {}, {}, {}
    for i in range(34):
        p, arm = f"p{i:02d}", "warned" if i < 19 else "chaos"
        key[p] = {"program": f"frag_sonnet_{'sort' if i % 2 else 'stack'}_{arm}_b{i:02d}"}
        wrong, s0, h = int(rng.integers(10, 50)), int(rng.integers(0, 10)), 48
        s1 = s0 + round((h - s0) * wrong / 50) if kind != "no effect" else s0
        cell = lambda k, deg: {"success": [1] * k + [0] * (50 - k), "correction_deg": deg}  # noqa: E731
        real[p] = {"original healthy": cell(h, [0.0] * 50), "original soft": cell(s0, [8.0] * wrong + [1.9] * (50 - wrong)), "off healthy": cell(h, [0.0] * 50), "off soft": cell(s1, [8.0] * 50)}
        good = {"wrong_correction": 2 * wrong, "healthy": 2 * h, "soft_elbow": 2 * s0, "healthy_off": 2 * h, "soft_elbow_off": 2 * s1}
        pred[p] = {"answer": good if kind != "constant" else dict.fromkeys(good, 50)}
        old[p] = [{"answer": None}, {"answer": {"healthy": 90, "weak_elbow": int(rng.integers(0, 60))}}]
    return pred, old, key, real


def test_perfect_predictions_are_recognised():
    o = report(table(*world("perfect")))
    assert o["tell"] == {"wrong": True, "s1": True} and o["useful"]
    assert abs(o["rank", "wrong", "inside task and group"][0] - 1) < 1e-9 and o["error", "s1", "opus"] < 1e-9 and o["error", "net", "opus"] < 1e-9


def test_constant_predictions_are_not():
    o = report(table(*world("constant")))
    assert o["tell"] == {"wrong": False, "s1": False} and not o["useful"] and o["rank", "s1", "inside task and group"][0] == 0


def test_no_effect_world():
    o = report(table(*world("no effect")))
    assert o["mean", "rescue"][0] == 0 and o["share back"] == 0 and o["error", "s1", "none"][0] < 1e-9 and not o["useful"]


def test_two_degree_limit_healthy_control_and_missing_answers():
    pred, old, key, real = world("perfect")
    real["p00"]["original soft"]["correction_deg"] = [1.99] * 25 + [2.0] * 25
    real["p00"]["off healthy"]["success"] = [0] * 50
    pred["p01"] = {"answer": None}
    rows = {r["p"]: r for r in table(pred, old, key, real)}
    assert rows["p00"]["wrong"] == 50 and rows["p00"]["healthy_change"] == -96 and rows["p00"]["net"] == rows["p00"]["rescue"] + 96
    assert "opus_s1" not in rows["p01"] and report(list(rows.values()))["mean", "s0"][0] >= 0
