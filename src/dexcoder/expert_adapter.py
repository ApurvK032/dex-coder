"""The human reference behind the controller interface. Never mounted in an agent's sandbox."""


class ExpertAdapter:
    """humanoid-vla's scripted expert behind the controller interface (the human reference).

    Under ``noisy_sensing`` it plans from the same noisy block poses controllers observe.
    """

    def __init__(self, env, observer) -> None:
        from humanoid_vla.envs.sort import PrivilegedState
        from humanoid_vla.policies.expert import ScriptedExpert

        self.expert = ScriptedExpert(env)
        if env.variant == "noisy_sensing":
            obs = observer._snapshot()
            true_state = env.privileged_state()
            noisy = PrivilegedState(
                block_pos={c: b["pos"] for c, b in obs["blocks"].items()},
                block_yaw={c: b["yaw"] for c, b in obs["blocks"].items()},
                bin_xy=true_state.bin_xy,
                target=true_state.target,
                destination=true_state.destination,
                qpos=true_state.qpos,
            )
            env.privileged_state = lambda: noisy  # instance attribute shadows the method
            try:
                self.expert.reset()
            finally:
                del env.privileged_state
        else:
            self.expert.reset()

    def act(self, obs):  # noqa: ARG002
        return self.expert.act()
