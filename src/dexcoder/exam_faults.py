"""Exam faults: used only to score finished controllers. Never mounted in an agent's sandbox."""

import mujoco
import numpy as np
from humanoid_vla.sim.hand import hand_targets

from dexcoder.faults import ARM, HAND, FaultyTaskEnv

JAM_CLOSURE = 0.25  # a jammed finger is stuck half curled

EXAM_FAULTS = {  # the main measure is the mean over these five
    "limp_middle_finger": {"limp": ("middle_0", "middle_1")},
    "jammed_middle_finger": {"jam": ("middle_0", "middle_1")},
    "wrong_wrist_sensor": {"sensor": {"wrist_roll": np.deg2rad(15.0)}},
    "slippery": {"friction": 0.15},
    "weak_elbow": {"weak": {"elbow": 0.08}},  # a soft elbow servo: 8% stiffness, still held up against gravity
}
EXTRA_FAULTS = {  # reported, but outside the main measure
    "jammed_index_finger": {"jam": ("index_0", "index_1")},
    "locked_wrist_roll": {"lock": ("wrist_roll",)},
    "locked_wrist_pitch": {"lock": ("wrist_pitch",)},
}
SENSITIVITY_FAULTS = {  # not planned: what weak_elbow was meant to be, found by an outside review
    "unsupported_elbow": {"weak": {"elbow": 0.08}, "unsupported": ("elbow",)},
}


class ExamTaskEnv(FaultyTaskEnv):
    FAULTS = {**EXAM_FAULTS, **EXTRA_FAULTS, **SENSITIVITY_FAULTS}

    def __init__(self, kind: str, fault: str) -> None:
        super().__init__(kind, fault)
        m, spec = self.model, self.spec
        for joint in spec.get("jam", ()):  # holds one position whatever it is told
            i = HAND.index(joint)
            act = self._hand_act[i]
            m.actuator_biasprm[act, 0] = m.actuator_gainprm[act, 0] * hand_targets(JAM_CLOSURE, self.side)[i]
            m.actuator_gainprm[act, 0] = 0
        for joint, scale in spec.get("weak", {}).items():
            i = ARM.index(joint)
            act = self._arm_act[i]
            m.actuator_gainprm[act, 0] *= scale
            m.actuator_biasprm[act, 1] *= scale
            # This only moves gravity compensation from the motor's force to a passive force: the elbow keeps it.
            m.jnt_actgravcomp[m.joint(self.arm_joints[i]).id] = 0
        if "friction" in spec:
            m.geom_friction[:, 0] *= spec["friction"]
        self._unsupported = [m.jnt_dofadr[m.joint(self.arm_joints[ARM.index(j)]).id] for j in spec.get("unsupported", ())]
        self._locked = [ARM.index(j) for j in spec.get("lock", ())]

    def reset_task(self, seed: int):
        goal = super().reset_task(seed)
        jammed = self.spec.get("jam", ())
        for joint in jammed:
            i = HAND.index(joint)
            self.data.qpos[self._hand_adr[i]] = hand_targets(JAM_CLOSURE, self.side)[i]
        if jammed:
            mujoco.mj_forward(self.model, self.data)
        return goal

    def _executed(self, action: np.ndarray) -> np.ndarray:
        action[self._locked] = np.asarray(self.config.home_arm)[self._locked]
        for dof in self._unsupported:  # takes this joint's gravity compensation away again, updated every control step
            self.data.qfrc_applied[dof] = -self.data.qfrc_gravcomp[dof]
        return action
