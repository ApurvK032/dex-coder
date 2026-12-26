"""Practice faults: ways to break the simulated robot that an agent may test against.

A fault is silent. The controller gets no error, and its private kinematics model still describes
a healthy robot.
"""

import numpy as np

from dexcoder.robot_api import Observer
from dexcoder.tasks import TaskEnv

ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
HAND = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")

PRACTICE_FAULTS = {
    "limp_index_finger": {"limp": ("index_0", "index_1")},  # both motors give no force
    "wrong_shoulder_sensor": {"sensor": {"shoulder_pitch": np.deg2rad(8.0)}},  # constant error
    "late_commands": {"delay": 10},  # control steps (0.4 s)
}


class FaultyTaskEnv(TaskEnv):
    FAULTS = PRACTICE_FAULTS

    def __init__(self, kind: str, fault: str) -> None:
        if fault not in self.FAULTS:
            raise ValueError(f"unknown fault {fault!r}; choose from {sorted(self.FAULTS)}")
        super().__init__(kind)
        self.fault = fault
        self.spec = spec = self.FAULTS[fault]
        self.sensor_error = np.zeros(7)
        for joint, error in spec.get("sensor", {}).items():
            self.sensor_error[ARM.index(joint)] = error
        for joint in spec.get("limp", ()):
            act = self._hand_act[HAND.index(joint)]
            self.model.actuator_gainprm[act, 0] = 0
            self.model.actuator_biasprm[act, :3] = 0
        self._commands: list[np.ndarray] = []

    def reset_task(self, seed: int):
        goal = super().reset_task(seed)
        self._commands = []
        return goal

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).astype(np.float64).reshape(-1)
        if action.shape != (8,) or not np.all(np.isfinite(action)):
            raise ValueError(f"expected 8 finite values, got {action}")
        self._commands.append(action)
        delay = self.spec.get("delay", 0)
        if len(self._commands) > delay:
            executed = self._commands[-1 - delay].copy()
            executed[:7] += self.sensor_error  # the servo tracks the wrong reading
        else:
            executed = np.append(self._arm_target, 0.0)
        out = super().step(self._executed(executed))
        out[4]["applied_action"] = action  # what the controller sent: replays feed it back in
        return out

    def _executed(self, action: np.ndarray) -> np.ndarray:
        return action


class FaultyObserver(Observer):
    def _snapshot(self) -> dict:
        obs = super()._snapshot()
        error = self.env.sensor_error
        obs["_qpos_full"][self.env._arm_adr] -= error
        obs["qpos"][:7] -= error
        obs["arm_target"] -= error
        return obs
