"""The practice simulator, healthy or with a practice fault ("fault:<name>"), and its observer."""

from dexcoder.faults import FaultyObserver, FaultyTaskEnv
from dexcoder.robot_api import Observer
from dexcoder.tasks import TaskEnv


def make_env(kind: str, variant: str = "nominal") -> TaskEnv:
    if variant == "nominal":
        return TaskEnv(kind)
    return FaultyTaskEnv(kind, variant.removeprefix("fault:"))


def make_observer(env: TaskEnv, nominal_model, seed: int) -> Observer:
    return (FaultyObserver if isinstance(env, FaultyTaskEnv) else Observer)(env, nominal_model, seed)
