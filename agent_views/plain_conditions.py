"""The practice simulator and its observer."""

from dexcoder.robot_api import Observer
from dexcoder.tasks import TaskEnv


def make_env(kind: str, variant: str = "nominal") -> TaskEnv:
    if variant != "nominal":
        raise ValueError("only the practice simulator is available here")
    return TaskEnv(kind)


def make_observer(env: TaskEnv, nominal_model, seed: int) -> Observer:
    return Observer(env, nominal_model, seed)
