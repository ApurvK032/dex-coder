"""Helpers for the agent's run_python tool (exploration only; scores never come from here).

    from dexcoder.explore import setup
    env, robot, task, observer = setup("sort", seed=100000)
    obs = observer.observe()
    env.step(action)  # 7 arm joint targets + closure
    setup("sort", seed=100000, fault="late_commands")  # the same scene on a broken robot

``env`` is a full simulator of the practice scene, so exploration may read anything in it
(``env.data``, ``env.model``). Controllers never get it: they see only ``robot``, ``task`` and
``obs``.
"""

from humanoid_vla.sim.scene import build_model

from dexcoder.conditions import make_env, make_observer
from dexcoder.robot_api import Observer, RobotInfo, robot_info
from dexcoder.tasks import PRACTICE_SEEDS, TaskEnv


def setup(kind: str = "sort", seed: int = PRACTICE_SEEDS[0], fault: str | None = None) -> tuple[TaskEnv, RobotInfo, dict, Observer]:
    if seed not in PRACTICE_SEEDS:
        raise ValueError(f"exploration uses practice seeds only ({PRACTICE_SEEDS.start}-{PRACTICE_SEEDS.stop - 1})")
    nominal = build_model()
    env = make_env(kind, f"fault:{fault}" if fault else "nominal")
    goal = env.reset_task(seed)
    return env, robot_info(env, nominal), goal.as_dict(), make_observer(env, nominal, seed)
