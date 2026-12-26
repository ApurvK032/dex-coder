"""Scoring conditions and layouts of the first two studies. Never mounted in an agent's sandbox.

In those studies this code sat in tasks.py and robot_api.py, which agents could read, and some did.
"""

from dataclasses import replace

import numpy as np
from humanoid_vla.envs.sort import SortEnv
from humanoid_vla.envs.task import COLORS

from dexcoder.robot_api import Observer, yaw_of

TEST_SEEDS = range(300_000, 300_100)

VARIANTS = ("nominal", "heavy_slippery", "weak_motors", "noisy_sensing")
HELD_OUT_VARIANTS = VARIANTS[1:]
# Camera-only mode (dexcoder.vision): the physics is nominal; the cameras change.
CAMERA_VARIANTS = ("lighting", "noisy_camera")
VISION_VARIANTS = ("nominal", "heavy_slippery", "weak_motors", *CAMERA_VARIANTS)


def prepare_scene(variant: str, scene):
    if variant not in (*VARIANTS, *CAMERA_VARIANTS):
        raise ValueError(f"unknown variant {variant!r}")
    if variant == "heavy_slippery":
        # Mass is set before compiling: editing a compiled model's masses leaves MuJoCo's
        # derived constants stale and made contacts unstable.
        scene = replace(scene, block_mass=scene.block_mass * HEAVY_MASS_SCALE)
    return scene


# noisy_sensing: per-episode bias plus per-step jitter on block poses, and one control step
# (40 ms) of observation delay.
POS_BIAS_STD = 0.004  # m
POS_JITTER_STD = 0.0015  # m
YAW_BIAS_STD = np.deg2rad(4.0)


class NoisyObserver(Observer):
    def __init__(self, env, nominal_model, seed: int) -> None:
        super().__init__(env, nominal_model, seed)
        self.rng = rng = np.random.default_rng([seed, 7])
        self.pos_bias = {c: rng.normal(0, POS_BIAS_STD, 3) * [1, 1, 0.3] for c in COLORS}
        self.yaw_bias = {c: float(rng.normal(0, YAW_BIAS_STD)) for c in COLORS}
        self._previous: dict | None = None

    def _current(self) -> dict:  # 40 ms delay: return the previous step's snapshot
        current = self._snapshot()
        obs, self._previous = (self._previous or current), current
        return obs

    def _block(self, color: str):
        pos = self.env.block_pos(color) + self.pos_bias[color] + self.rng.normal(0, POS_JITTER_STD, 3)
        yaw = yaw_of(self.env.block_quat(color)) + self.yaw_bias[color]
        return pos, np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]), yaw


HEAVY_MASS_SCALE = 3.0  # blocks weigh 150 g instead of 50 g
SLIPPERY_FRICTION_SCALE = 0.5  # sliding friction of every surface, fingers included
WEAK_STIFFNESS_SCALE = 0.5  # arm and hand position-servo stiffness


def apply_physics_variant(env: SortEnv, variant: str) -> None:
    """Change the compiled world in place (block mass is set before compiling, above).
    Sensing variants are applied by the observer, not here."""
    m = env.model
    if variant in ("nominal", "noisy_sensing", *CAMERA_VARIANTS):
        return
    if variant == "heavy_slippery":
        m.geom_friction[:, 0] *= SLIPPERY_FRICTION_SCALE
        return
    if variant == "weak_motors":
        for act in (*env._arm_act, *env._hand_act):
            m.actuator_gainprm[act, 0] *= WEAK_STIFFNESS_SCALE
            m.actuator_biasprm[act, 1] *= WEAK_STIFFNESS_SCALE
            m.actuator_biasprm[act, 2] *= np.sqrt(WEAK_STIFFNESS_SCALE)
        m.jnt_actgravcomp[:] = 0  # the arm now sags under its own weight
        return
    raise ValueError(f"unknown variant {variant!r}")
