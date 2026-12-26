"""The simulator and observer for one condition: "nominal", a study 1-2 variant, or "fault:<name>".

An agent's sandbox gets its own version of this file (agent_views/).
"""

from dexcoder.robot_api import Observer
from dexcoder.tasks import TaskEnv


def make_env(kind: str, variant: str = "nominal") -> TaskEnv:
    if not variant.startswith("fault:"):
        return TaskEnv(kind, variant)
    from dexcoder.exam_faults import ExamTaskEnv
    from dexcoder.faults import PRACTICE_FAULTS, FaultyTaskEnv

    fault = variant.removeprefix("fault:")
    return (FaultyTaskEnv if fault in PRACTICE_FAULTS else ExamTaskEnv)(kind, fault)


def make_observer(env: TaskEnv, nominal_model, seed: int) -> Observer:
    if hasattr(env, "sensor_error"):
        from dexcoder.faults import FaultyObserver

        return FaultyObserver(env, nominal_model, seed)
    if env.variant == "noisy_sensing":
        from dexcoder.hidden import NoisyObserver

        return NoisyObserver(env, nominal_model, seed)
    return Observer(env, nominal_model, seed)
