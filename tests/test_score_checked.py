"""score_checked.py refuses results that belong to something else. The scorer is the real one; only the simulation is replaced."""

import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "fault_study"


@pytest.fixture
def scorer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.delitem(sys.modules, "score_faults", raising=False)
    spec = importlib.util.spec_from_file_location("score_checked", SCRIPTS / "score_checked.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.jobs = []

    def job(controller, kind, condition, seeds, out, scratch):
        module.jobs.append((Path(controller).stem, condition))
        won = "WORKS" in Path(controller).read_text()
        res = {"successes": won * len(seeds), "n": len(seeds), "outcomes": {"success" if won else "timeout": len(seeds)},
               "per_layout": str(int(won)) * len(seeds), "episodes": [{"seed": s} for s in seeds]}
        Path(out).write_text(json.dumps(res))
        return out, res

    monkeypatch.setattr(module.SF, "job", job)
    monkeypatch.setattr(module.SF, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(module.SF, "REPO", tmp_path)
    return module


def ask(program, *conditions, name="s"):
    return ["--set", name, "--controllers", str(program), "--conditions", *(conditions or ["nominal"]), "--layouts", "320000", "2", "--workers", "1"]


def won(tmp_path, program="my_sort", condition="nominal"):
    return json.loads((tmp_path / "outputs/scores/s.json").read_text())["scores"][program][condition]["successes"]


def test_the_old_scorer_keeps_a_zero_for_a_program_that_exists_now(scorer, tmp_path, monkeypatch):
    """The problem itself, so that nobody removes the check believing that it cannot happen."""
    program = tmp_path / "my_sort.py"
    monkeypatch.setattr(sys, "argv", ["score_faults.py", *ask(program)])
    scorer.SF.main()
    program.write_text("# WORKS")
    scorer.SF.main()
    assert won(tmp_path) == 0 and scorer.jobs == []


def test_a_missing_program_is_refused_and_leaves_nothing_behind(scorer, tmp_path):
    program = tmp_path / "my_sort.py"
    with pytest.raises(SystemExit, match="no such program"):
        scorer.main(ask(program))
    assert not (tmp_path / "outputs").exists()
    program.write_text("# WORKS")
    assert scorer.main(ask(program)) == 0 and won(tmp_path) == 2


def test_the_same_request_reuses_its_results(scorer, tmp_path):
    program = tmp_path / "my_sort.py"
    program.write_text("# WORKS")
    scorer.main(ask(program))
    scorer.main(ask(program))
    assert scorer.jobs == [("my_sort", "nominal")]
    scorer.main(ask(program, "nominal", "slippery"))  # more conditions for the same program: only the new one runs
    assert scorer.jobs[1:] == [("my_sort", "slippery")]


def test_a_changed_program_is_refused(scorer, tmp_path):
    program = tmp_path / "my_sort.py"
    program.write_text("# fails")
    scorer.main(ask(program))
    program.write_text("# WORKS")
    with pytest.raises(SystemExit, match="has changed since"):
        scorer.main(ask(program))


def test_other_scoring_code_is_refused(scorer, tmp_path, monkeypatch):
    program = tmp_path / "my_sort.py"
    program.write_text("# WORKS")
    scorer.main(ask(program))
    monkeypatch.setattr(scorer, "fingerprint", lambda: "another version")
    with pytest.raises(SystemExit, match="other scoring code"):
        scorer.main(ask(program))


def test_results_nobody_asked_for_are_refused(scorer, tmp_path):
    program = tmp_path / "my_sort.py"
    program.write_text("# WORKS")
    scorer.main(ask(program, "nominal", "slippery"))
    with pytest.raises(SystemExit, match="my_sort__slippery.*not asked for"):
        scorer.main(ask(program, "nominal"))
    other = tmp_path / "other_sort.py"
    other.write_text("# WORKS")
    with pytest.raises(SystemExit, match="my_sort__nominal.*not asked for"):
        scorer.main(ask(other, "nominal"))


def test_results_without_a_record_are_refused(scorer, tmp_path):
    program = tmp_path / "my_sort.py"
    program.write_text("# WORKS")
    scorer.main(ask(program))
    (tmp_path / "outputs/scores/s/record.json").unlink()  # like every folder that score_faults.py filled alone
    with pytest.raises(SystemExit, match="no record"):
        scorer.main(ask(program))


def test_two_programs_with_one_name_are_refused(scorer, tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "my_sort.py").write_text("# WORKS")
    request = ask(tmp_path / "a/my_sort.py")
    request.insert(request.index("--conditions"), str(tmp_path / "b/my_sort.py"))
    with pytest.raises(SystemExit, match="two programs are called my_sort"):
        scorer.main(request)


def test_a_program_that_changes_during_scoring_is_noticed(scorer, tmp_path, monkeypatch):
    program = tmp_path / "my_sort.py"
    program.write_text("# WORKS")
    real = scorer.SF.job

    def job(*args):
        out = real(*args)
        program.write_text("# edited meanwhile")
        return out

    monkeypatch.setattr(scorer.SF, "job", job)
    with pytest.raises(SystemExit, match="DO NOT USE"):
        scorer.main(ask(program))
