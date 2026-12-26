"""The fragility study: sealed sandboxes, faults that act, matched groups, and spending limits."""

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dexcoder import agent as A
from dexcoder import trials as T
from dexcoder.agent_view import REPO, VIEWS, build_views, view_binds
from dexcoder.conditions import make_env, make_observer
from dexcoder.exam_faults import EXAM_FAULTS, EXTRA_FAULTS, SENSITIVITY_FAULTS
from dexcoder.faults import PRACTICE_FAULTS
from dexcoder.ledger import Ledger, call_cost
from dexcoder.prompts import FAULT_PARAMETER, system_prompt, tools_for
from dexcoder.sandbox import sandboxed_command
from dexcoder.tasks import PRACTICE_SEEDS
from tests.fake_client import FakeClient
from tests.marks import needs_sandbox

SECRETS = (r"slipper|heavy|weak_|noisy|jam|exam|TEST_SEEDS|300_?000|friction_scale|geom_friction\s*\[|"
           r"limp_middle|wrong_wrist|locked|ScriptedExpert|HARDWARE_NOTE")
FAULTS = [*PRACTICE_FAULTS, *EXAM_FAULTS, *EXTRA_FAULTS, *SENSITIVITY_FAULTS]


@pytest.fixture(scope="module", autouse=True)
def views():
    build_views()


def in_sandbox(view: str, code: str, tmp_path: Path) -> str:
    script = tmp_path / "s.py"
    script.write_text(code)
    cmd = sandboxed_command([str(REPO / ".venv/bin/python"), "-E", "-s", str(script)], writable=[tmp_path], binds=view_binds(view))
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=100, env={"PATH": "/usr/bin:/bin", "HOME": "/tmp", "MUJOCO_GL": "disable"})
    return p.stdout + p.stderr


@needs_sandbox
@pytest.mark.parametrize("view", ["plain", "chaos"])
def test_agent_cannot_find_the_exam(view, tmp_path):
    """Search every project file an agent can open for scoring conditions."""
    code = f"""
import os, re
root, hits, files = {str(REPO)!r}, [], []
for d, _, names in os.walk(root):
    if '/.venv/' in d + '/' or 'mujoco_menagerie' in d: continue
    for n in names:
        p = os.path.join(d, n); files.append(os.path.relpath(p, root))
        for i, line in enumerate(open(p, errors='replace'), 1):
            if re.search({SECRETS!r}, line, re.I): hits.append((files[-1], i, line.strip()[:100]))
print('FILES', sorted(f for f in files if f.startswith('src')))
print('HITS', hits)
for m in ('hidden', 'exam_faults', 'expert_adapter', 'prompts', 'evaluate'):
    try: __import__('dexcoder.' + m); print('LEAK', m)
    except ImportError: pass
try: import humanoid_vla.policies; print('LEAK expert')
except ImportError: pass
"""
    out = in_sandbox(view, code, tmp_path)
    assert "HITS []" in out, out
    assert "LEAK" not in out, out
    assert ("faults.py" in out) == (view == "chaos"), out


@needs_sandbox
def test_only_the_chaos_view_can_break_the_robot(tmp_path):
    code = """
import inspect
from dexcoder.explore import setup
print('fault' in inspect.signature(setup).parameters)
env, robot, task, obs = setup('stack', 100003)
env.step([*robot.home_arm, 0.0]); print(task['instruction'], sorted(obs.observe()))
"""
    plain, chaos = in_sandbox("plain", code, tmp_path), in_sandbox("chaos", code, tmp_path)
    assert plain.startswith("False") and chaos.startswith("True"), plain + chaos
    assert plain.split("\n", 1)[1] == chaos.split("\n", 1)[1]
    out = in_sandbox("chaos", """
from dexcoder.explore import setup
for f in ('limp_index_finger', 'wrong_shoulder_sensor', 'late_commands'):
    env, robot, task, obs = setup('sort', 100003, fault=f); env.step([*robot.home_arm, 0.0]); obs.observe(); print('ok', f)
try: setup('sort', 100003, fault='limp_middle_finger')
except ValueError as e: print('refused', e)
""", tmp_path)
    assert out.count("ok ") == 3 and "refused" in out and "wrist" not in out, out


@pytest.mark.parametrize("fault", FAULTS)
def test_every_fault_changes_the_motion(fault):
    """Same commands, healthy and broken robot, squeezing the target cube."""
    from humanoid_vla.sim.scene import build_model

    def roll(variant):
        env = make_env("sort", variant)
        env.reset_task(310_000)
        action = np.append(np.asarray(env.config.home_arm) + [0.15, 0, 0.1, 0.2, 0.3, 0.2, 0.2], 0.9)
        target = env._block_qpos[env.goal.target]
        path = []
        for i in range(60):
            if i == 30:  # put the target cube in the closing hand
                env.data.qpos[target : target + 3] = env.data.site("grasp_site").xpos
            env.step(action)
            path.append(env.data.qpos.copy())
        return np.array(path), make_observer(env, build_model(), 310_000).observe()

    (q0, o0), (q1, o1) = roll("nominal"), roll(f"fault:{fault}")
    assert max(np.abs(q0 - q1).max(), np.abs(o0["grasp_site_pos"] - o1["grasp_site_pos"]).max()) > 0.01


def test_groups_differ_only_as_intended():
    p = {arm: system_prompt("sort", 40, 3.0, 25.0, arm=arm) for arm in ("normal", "warned", "chaos")}
    assert "Broken hardware" not in p["normal"] and "fault" not in p["normal"].lower()
    note = p["warned"].replace(p["normal"].split("# How your work is scored")[0], "").split("# How your work is scored")[0]
    assert p["warned"].replace(note, "") == p["normal"]
    extra = p["chaos"].split(note)[1].split("# How your work is scored")[0]
    assert p["chaos"].replace(extra, "") == p["warned"] and "break the practice robot" in extra
    assert tools_for("state", "normal") == tools_for("state", "warned")
    assert sorted(FAULT_PARAMETER["enum"]) == sorted(PRACTICE_FAULTS)
    everything = json.dumps([p, tools_for("state", "chaos")]).lower()
    assert not re.search(r"middle finger (gives|is)|wrist.sensor|slipper|weak (elbow|motor)|elbow|jammed|locked", everything)


def fake_run(tmp_path, monkeypatch, arm, script, **cfg):
    monkeypatch.setattr(A, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(A, "STOP_FILE", tmp_path / "STOP")
    client = FakeClient(script)
    config = A.RunConfig(run_id=arm, kind="sort", model="claude-sonnet-5-6", max_turns=20, arm=arm, **cfg)
    state = A.AgentRun(config, Ledger(tmp_path / "l.jsonl", 50), client, sandbox=True).run()
    lines = [json.loads(x) for x in (tmp_path / "runs" / arm / "transcript.jsonl").read_text().splitlines()]
    return state, [x["tool_results"][0] for x in lines], client


GRASPER = (REPO / "results/controllers/sort_opus_1.py")


@needs_sandbox
@pytest.mark.parametrize("arm", ["normal", "warned", "chaos"])
def test_scripted_run_per_group(arm, tmp_path, monkeypatch):
    script = [("write_controller", {"code": GRASPER.read_text()}),
              ("run_trials", {"num_episodes": 4}),
              ("run_trials", {"num_episodes": 4, "fault": "late_commands"}),
              ("run_trials", {"num_episodes": 2, "fault": "limp_middle_finger"}),
              ("submit", {"notes": "x"})]
    state, results, _ = fake_run(tmp_path, monkeypatch, arm, script)
    assert state.end_reason == "submitted"
    assert state.trials[0]["outcomes"].get("success", 0) >= 3, state.trials[0]
    assert results[2]["is_error"] == (arm != "chaos") and results[3]["is_error"]
    if arm == "chaos":
        assert "late_commands" in results[2]["content"][0]["text"] and state.trials[1]["fault"] == "late_commands"
        assert "integrity_mismatch" not in state.trials[1]["outcomes"] and "sandbox_error" not in state.trials[1]["outcomes"]
    assert not list((tmp_path / "runs" / arm).rglob("traj_*.npz"))


def test_out_of_credit_stops_every_run(tmp_path, monkeypatch):
    class Broke(FakeClient):
        def stream(self, **params):
            raise RuntimeError("Your credit balance is too low to access the Anthropic API.")

    monkeypatch.setattr(A, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(A, "STOP_FILE", tmp_path / "STOP")
    cfg = A.RunConfig(run_id="broke", kind="sort", model="claude-sonnet-5-6")
    state = A.AgentRun(cfg, Ledger(tmp_path / "l.jsonl", 50), Broke([]), sandbox=False).run()
    assert state.end_reason.startswith("harness error") and (tmp_path / "STOP").exists()


@needs_sandbox
@pytest.mark.parametrize("variant", ["fault:" + f for f in FAULTS])
def test_replay_matches_the_sandbox(variant, tmp_path):
    eps = T.run_trials(str(GRASPER), "sort", variant, [310_000, 310_001], tmp_path, workers=2, keep_trajectories=False)
    assert not {"integrity_mismatch", "sandbox_error", "controller_error"} & {e.outcome for e in eps}, T.outcome_counts(eps)


def test_prices():
    m = 1_000_000
    assert call_cost("claude-sonnet-5-6", {"input_tokens": m, "output_tokens": m}) == pytest.approx(12)
    assert call_cost("claude-sonnet-5-6", {"cache_read_input_tokens": m, "cache_creation_input_tokens": m}) == pytest.approx(2.6)
    assert call_cost("claude-haiku-5-5", {"input_tokens": 100_000}) == pytest.approx(0.01)
    assert call_cost("claude-haiku-5-5", {"input_tokens": 100_001}) == pytest.approx(0.05, rel=1e-3)


def test_rebuilding_views_does_not_disturb_running_agents():
    before = {p: p.stat().st_ino for p in VIEWS.rglob("*.py")}
    assert before and build_views() is False
    assert {p: p.stat().st_ino for p in VIEWS.rglob("*.py")} == before


def elbow_support(fault, kind="sort"):
    """Largest gravity support needed at the elbow, largest support given, and what changed at the other joints."""
    env = make_env(kind, f"fault:{fault}")
    env.reset_task(PRACTICE_SEEDS[3])
    dofs = [env.model.jnt_dofadr[env.model.joint(j).id] for j in env.arm_joints]
    home, need, given, others = np.asarray(env.config.home_arm), [], [], []
    for k in range(6):  # settle at different arm poses
        for _ in range(40):
            env.step(np.append(home + 0.3 * np.sin(k + np.arange(7)), 0.0))
        g = env.data.qfrc_gravcomp[dofs]
        s = g + env.data.qfrc_applied[dofs]
        need.append(abs(g[3]))
        given.append(abs(s[3]))
        others.append(np.abs(np.delete(s - g, 3)).max())
    return max(need), max(given), max(others)


def test_weak_elbow_keeps_its_gravity_support():
    """Found by an outside review: the planned fault is a soft elbow, not an unsupported one."""
    need, given, _ = elbow_support("weak_elbow")
    assert need > 1.0 and given == pytest.approx(need)


def test_unsupported_elbow_gets_none_and_the_other_joints_keep_theirs():
    need, given, others = elbow_support("unsupported_elbow")
    assert need > 1.0 and given < 0.02 * need and others == 0


def test_results_of_a_dead_worker_or_of_other_layouts_do_not_count(tmp_path):
    import json

    from dexcoder.trials import _load_worker

    stem = tmp_path / "worker_0"
    record = {"seed": 5, "provisional_outcome": "timeout"}
    np.savez(stem.with_suffix(".npz"), seed_5=np.zeros((0, 8)))
    stem.with_suffix(".json").write_text(json.dumps([record]))
    assert _load_worker(stem, [5], None)[0] == [record]
    assert _load_worker(stem, [6], None)[0][0]["provisional_outcome"] == "sandbox_error"
    stem.with_suffix(".json").unlink()  # what launch() does when the worker's exit code is not zero
    assert _load_worker(stem, [5], None)[0][0]["provisional_outcome"] == "sandbox_error"
