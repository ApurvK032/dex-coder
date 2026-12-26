"""verify_study.py accepts the published files and notices planted mistakes."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify_study as V

NAME, SLOW = "frag_sonnet_sort_warned_b03", "frag_sonnet_stack_chaos_b14"


@pytest.fixture(scope="module")
def published():
    return V.load()


@pytest.fixture
def d(published):
    return copy.deepcopy(published)


def test_published_files_pass(published, capsys):
    assert V.report(published) == 0
    text = capsys.readouterr().out
    assert "3,400 of 3,400" in text and "300 of 300" in text and "14 recorded, 14 run again, 0 of them solved, 0 open" in text
    assert V.structure(published)[1] == {"main": 27000, "extra": 9000, "selection": 12000, "elbow": 3000, "follow-up": 8500}


def test_both_shares(published):
    share = V.came_back(published["measured"])
    assert share["raw"] == pytest.approx(53.5135, abs=1e-3) and share["healthy-adjusted"] == pytest.approx(53.4234, abs=1e-3)


def test_a_missing_layout_or_condition_is_noticed(d):
    d["scores"]["study"][NAME]["slippery"]["episodes"].pop()
    del d["scores"]["elbow"][NAME]["unsupported_elbow"]
    assert len(V.structure(d)[0]) == 2 and V.report(d) == 1


def test_a_different_repeat_is_noticed(d):
    d["measured"]["p29"]["original soft"]["time"][7] += 0.04
    assert [total - same for same, total in V.reproduced(d).values()] == [1, 0]
    assert V.structure(d)[0] == [] and V.report(d) == 1


def test_an_error_without_a_retry_is_open(d, capsys):
    d["retries"] = [r for r in d["retries"] if r["seed"] != 320018]
    assert V.report(d) == 1 and "1 open" in capsys.readouterr().out


def test_a_retry_that_succeeds_is_not_hidden(d, capsys):
    retry = next(r for r in d["retries"] if (r["condition"], r["seed"]) == ("jammed_middle_finger", 320000))
    retry["result"] |= {"outcome": "success", "error": None}
    assert V.report(d) == 1 and "1 of them solved" in capsys.readouterr().out


def test_a_new_error_is_not_covered_by_old_retries(d):
    d["scores"]["study"][SLOW]["slippery"]["episodes"][0] |= {"outcome": "controller_error", "error": "x"}
    assert sum(r["retry"] is None for r in V.exceptions(d)[0]) == 1
