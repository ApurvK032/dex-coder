import numpy as np
import mujoco

D2R = np.pi / 180.0

# Grasp site relative to the cube centre at grasp time
GRASP_DX = -0.004      # along the site x axis (finger direction)
GRASP_DZ = 0.011       # world up
SAFE_Z = 0.925         # site height for approach / transport
PLACE_CUBE_Z = 0.822   # cube centre height at release: set down low inside the bin
PLACE_DX = -0.008      # cube goal relative to bin centre along the finger axis (room for fingers)
PLACE_PSI = {"left": 6.0, "right": -10.0}  # hand heading over each bin (deg)
# preferred arm posture: elbow held out, away from the body
POSTURE = np.array([0.0, -0.55, 0.5, 0.2, -0.9, 0.3, -0.1])
POSTURE_GAIN = np.array([0.0, 0.12, 0.12, 0.0, 0.08, 0.0, 0.02])
RETRY_OFFSETS = ((0, 0), (0, 0), (0.012, 0), (-0.012, 0), (0, 0.014), (0, -0.014))
ARM_PARTS = ("right_shoulder", "right_elbow", "right_wrist", "right_hand")


def R_top(psi):
    """Palm-down hand orientation with fingers pointing at heading psi."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


def quat_to_mat(q):
    m = np.zeros(9)
    q = np.asarray(q, float)
    mujoco.mju_quat2Mat(m, q / (np.linalg.norm(q) + 1e-12))
    return m.reshape(3, 3)


def cube_yaw(quat):
    """Heading of a horizontal cube face (works whichever face is up)."""
    R = quat_to_mat(quat)
    i = int(np.argmin(np.abs(R[2, :])))
    return float(np.arctan2(R[1, i], R[0, i]))


def rotvec(R0, R1):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (R1 @ R0.T).ravel())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def rot_from_vec(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = dict(task)
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.jp = np.zeros((3, self.m.nv))
        self.jr = np.zeros((3, self.m.nv))
        self.dt = robot.control_dt
        self.target = task["target"]
        self.bin = np.array(robot.bin_xy[task["destination"]], float)
        self.q_cmd = np.array(robot.home_arm, float)
        self.closure = 0.0
        self.blocks = {}
        self.state = "init"
        self.k = 0               # steps in current state
        self.traj = None
        self.offset = np.zeros(3)  # integral correction of site position
        self.attempts = 0
        self.lost = 0

    # ---------------------------------------------------------------- kinematics
    def fk(self, q):
        self.d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=60):
        q = np.array(q0, float)
        lower, upper = self.r.arm_lower, np.array(self.r.arm_upper, float)
        upper[1] = -0.08  # keeps the upper arm clear of the torso
        for it in range(iters):
            pc, Rc = self.fk(q)
            ep = p - pc
            er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
            if ep @ ep < 4e-8 and er @ er < 4e-6 and it >= 8:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
            J = np.vstack([self.jp[:, self.r.arm_dof_adr], 0.3 * self.jr[:, self.r.arm_dof_adr]])
            e = np.concatenate([ep, 0.3 * er])
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            null = POSTURE_GAIN * (POSTURE - q)
            dq = Ji @ (e - J @ null) + null   # posture pull in the null space
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lower, upper)
        return q

    def ik_error(self, q, p, R):
        pc, Rc = self.fk(q)
        ang = np.arccos(np.clip((np.trace(Rc.T @ R) - 1) / 2, -1, 1))
        return np.linalg.norm(pc - p), ang

    def self_collides(self, q, closure=0.0):
        """True if the arm or hand would touch anything that is not a cube."""
        self.d.qpos[self.r.arm_qpos_adr] = q
        curl = 3.0 * closure, 0.8 * closure   # index / middle joints for closure <= 0.5
        self.d.qpos[self.r.hand_qpos_adr] = [0, 0.25, 0, curl[0], curl[1], curl[0], curl[1]]
        mujoco.mj_forward(self.m, self.d)
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            a = self.m.body(self.m.geom(con.geom1).bodyid[0]).name
            b = self.m.body(self.m.geom(con.geom2).bodyid[0]).name
            if a.startswith(ARM_PARTS) != b.startswith(ARM_PARTS) and "block" not in a + b and con.dist < 0:
                return True
        return False

    # ---------------------------------------------------------------- perception
    def update_blocks(self, obs):
        for name, b in obs["blocks"].items():
            pos = np.array(b["pos"], float)
            yaw = cube_yaw(b["quat"])
            z = np.exp(4j * yaw)
            f = self.blocks.get(name)
            if f is None:
                self.blocks[name] = {"pos": pos, "z": z, "jumps": 0, "n": 1}
                continue
            # restart the average only if the cube has really moved (not a noise spike)
            f["jumps"] = f["jumps"] + 1 if np.linalg.norm(pos - f["pos"]) > 0.025 else 0
            if f["jumps"] >= 3:
                self.blocks[name] = {"pos": pos, "z": z, "jumps": 0, "n": 1}
            elif f["jumps"] == 0:
                f["n"] += 1
                a = max(0.15, 1.0 / f["n"])
                f["pos"] = f["pos"] + a * (pos - f["pos"])
                f["z"] = f["z"] + a * (z - f["z"])

    # ---------------------------------------------------------------- planning
    def neighbor_penalty(self, c, psi):
        x = np.array([np.cos(psi), np.sin(psi)])
        z = np.array([-np.sin(psi), np.cos(psi)])
        # sign of the lateral axis does not matter: the footprint is symmetric
        pen = 0.0
        for name, b in self.blocks.items():
            if name == self.target or b["pos"][2] < 0.75:
                continue
            rel = b["pos"][:2] - c[:2]
            u, v = rel @ x, rel @ z
            for (u0, u1, hv, w) in ((-0.064, -0.028, 0.018, 1.0), (0.015, 0.075, 0.044, 0.35)):
                du = max(u0 - u, 0.0, u - u1)
                dv = max(abs(v) - hv, 0.0)
                gap = np.hypot(du, dv) - 0.033
                if gap < 0.008:
                    pen += w * (0.008 - gap) / 0.02
        return pen

    def plan_grasp(self, obs):
        b = self.blocks[self.target]
        c = b["pos"].copy()
        base = float(np.angle(b["z"])) / 4.0   # in [-45, 45] deg
        cands = []
        for k in (-1, 0, 1):
            for delta in (0, -15, 15, -30, 30):
                psi = base + k * np.pi / 2 + delta * D2R
                if not -70 * D2R <= psi <= 70 * D2R:
                    continue
                cost = 3.0 * self.neighbor_penalty(c, psi) + 0.6 * abs(delta * D2R) + 0.35 * abs(psi + 8 * D2R)
                cands.append((cost, psi))
        cands.sort()
        best = None
        for cost, psi in cands:
            R = R_top(psi)
            g = self.grasp_point(c, R)
            total = cost
            q = self.ik(g + [0, 0, 0.09], R, self.q_cmd, 150)
            e1, a1 = self.ik_error(q, g + [0, 0, 0.09], R)
            q2 = self.ik(g, R, q, 100)
            e2, a2 = self.ik_error(q2, g, R)
            total += 100 * max(e1 - 0.003, 0) + 100 * max(e2 - 0.003, 0) + max(a1 - 0.04, 0) * 3 + max(a2 - 0.04, 0) * 3
            if best is None or total < best[0]:
                # includes the fingers sweeping down as they close (bin walls!)
                if self.self_collides(q) or any(self.self_collides(q2, f) for f in (0.0, 0.18, 0.28, 0.4)):
                    total += 1.0
            if best is None or total < best[0]:
                best = (total, psi)
            if best[0] <= cost + 1e-6:
                break
        return best[1]

    def grasp_point(self, c, R):
        # after repeated failures probe around the measured position (it may be biased)
        du, dv = RETRY_OFFSETS[self.attempts % len(RETRY_OFFSETS)]
        g = c + (GRASP_DX + du) * R[:, 0] + dv * R[:, 2]
        g[2] = max(c[2], 0.803) + GRASP_DZ
        return g

    # ---------------------------------------------------------------- motion
    def start(self, state):
        self.state = state
        self.k = 0
        self.settle = 0
        self.traj = None

    def make_traj(self, p1, R1, speed=0.35, rot_speed=2.0, min_T=0.2):
        p0, R0 = self.fk(self.q_cmd)
        p0 = p0 - self.offset
        w = rotvec(R0, R1)
        dist = np.linalg.norm(p1 - p0)
        q1 = self.ik(p1 + self.offset, R1, self.q_cmd, 150)
        dq = np.max(np.abs(q1 - self.q_cmd))
        T = max(dist / speed, np.linalg.norm(w) / rot_speed, dq / 1.3, min_T)
        self.traj = {"p0": p0, "p1": np.array(p1, float), "R0": R0, "w": w, "T": T, "s": 0.0}

    def follow(self):
        """Advance the trajectory one step. Returns True once it has finished."""
        tr = self.traj
        tr["s"] = min(1.0, tr["s"] + self.dt / tr["T"])
        s = tr["s"]
        a = s * s * (3 - 2 * s)
        a = 0.5 * a + 0.5 * s
        p = tr["p0"] + a * (tr["p1"] - tr["p0"])
        R = rot_from_vec(a * tr["w"]) @ tr["R0"]
        q = self.ik(p + self.offset, R, self.q_cmd, 40)
        step = q - self.q_cmd
        self.q_cmd = self.q_cmd + np.clip(step, -0.08, 0.08)
        return s >= 1.0

    def servo(self, obs, p, R, gain=0.15):
        """Hold pose (p, R), integrating out the measured position error."""
        err = p - np.array(obs["grasp_site_pos"])
        if np.linalg.norm(err) < 0.06:
            self.offset = np.clip(self.offset + gain * err, -0.035, 0.035)
        q = self.ik(p + self.offset, R, self.q_cmd, 40)
        self.q_cmd = self.q_cmd + np.clip(q - self.q_cmd, -0.08, 0.08)
        return np.linalg.norm(err)

    def holding(self, obs):
        pos = np.array(obs["blocks"][self.target]["pos"])
        return np.linalg.norm(pos - np.array(obs["grasp_site_pos"])) < 0.065

    def in_bin(self, pos):
        h = self.r.bin_inner_half_size
        return bool(np.all(np.abs(pos[:2] - self.bin) < h) and pos[2] < self.r.table_height + self.r.bin_wall_height)

    # ---------------------------------------------------------------- policy
    def act(self, obs):
        if self.state in ("init", "rise", "approach", "descend", "done"):
            self.update_blocks(obs)
        self.k += 1
        getattr(self, "s_" + self.state)(obs)
        return np.concatenate([self.q_cmd, [np.clip(self.closure, 0.0, 1.0)]])

    def s_init(self, obs):
        self.d.qpos[:] = obs["kin"].qpos
        self.q_cmd = np.array(obs["arm_target"], float)
        self.psi = self.plan_grasp(obs)
        self.start("approach")

    def s_rise(self, obs):
        """Open the hand and go straight up before trying again."""
        self.closure = max(0.0, self.closure - 0.1)
        if self.traj is None:
            p, R = self.fk(self.q_cmd)
            p = p - self.offset
            p[2] = max(p[2], SAFE_Z)
            self.make_traj(p, R, speed=0.25)
        if self.follow() and self.closure <= 0.0:
            self.attempts += 1
            self.psi = self.plan_grasp(obs)
            self.start("approach")

    def s_approach(self, obs):
        self.closure = 0.0
        c = self.blocks[self.target]["pos"]
        R = R_top(self.psi)
        g = self.grasp_point(c, R)
        pre = g + [0, 0, 0.0]
        pre[2] = max(SAFE_Z, g[2] + 0.09)
        if self.traj is None:
            self.make_traj(pre, R, speed=0.4)
        self.traj["p1"] = pre
        if self.follow():
            err = self.servo(obs, pre, R)
            self.settle += 1
            if (err < 0.008 and self.settle >= 3) or self.settle > 20:
                self.settle = 0
                self.start("descend")

    def s_descend(self, obs):
        c = self.blocks[self.target]["pos"]
        R = R_top(self.psi)
        g = self.grasp_point(c, R)
        if self.traj is None:
            self.make_traj(g, R, speed=0.17)
            self.settle = 0
        self.traj["p1"] = g
        if self.follow():
            err = self.servo(obs, g, R, gain=0.2)
            self.settle += 1
            speed = np.max(np.abs(obs["qvel"][:7]))
            if (err < 0.006 and speed < 0.15 and self.settle >= 4) or self.settle > 25:
                self.settle = 0
                self.grasp_g = g.copy()
                self.grasp_R = R
                self.start("close")

    def s_close(self, obs):
        self.closure = min(1.0, self.closure + self.dt / 0.55)
        self.servo(obs, self.grasp_g, self.grasp_R, gain=0.05)
        if self.closure >= 1.0:
            self.settle += 1
            if self.settle >= 7:
                self.settle = 0
                self.start("lift")

    def s_lift(self, obs):
        self.closure = 1.0
        top = self.grasp_g.copy()
        top[2] = SAFE_Z
        if self.traj is None:
            self.make_traj(top, self.grasp_R, speed=0.22)
        done = self.follow()
        if done:
            self.servo(obs, top, self.grasp_R, gain=0.1)
            self.settle += 1
            if self.settle >= 3:
                self.settle = 0
                if self.holding(obs) and obs["blocks"][self.target]["pos"][2] > 0.85:
                    self.lost = 0
                    self.off_local = None
                    self.update_offset(obs)
                    self.start("carry")
                else:
                    self.start("rise")

    def update_offset(self, obs):
        """Cube centre in the hand frame."""
        R = np.array(obs["grasp_site_mat"]).reshape(3, 3)
        rel = R.T @ (np.array(obs["blocks"][self.target]["pos"]) - np.array(obs["grasp_site_pos"]))
        if np.linalg.norm(rel) > 0.065:
            return
        self.off_local = rel if self.off_local is None else self.off_local + 0.2 * (rel - self.off_local)

    def check_lost(self, obs):
        self.lost = 0 if self.holding(obs) else self.lost + 1
        if self.lost >= 3:
            self.lost = 0
            self.blocks.pop(self.target, None)
            self.update_blocks(obs)
            self.start("rise")
            return True
        return False

    def place_pose(self, cube_z):
        R = R_top(PLACE_PSI[self.task["destination"]] * D2R)
        p = np.array([self.bin[0], self.bin[1], cube_z]) + PLACE_DX * R[:, 0] - R @ self.off_local
        return p, R

    def s_carry(self, obs):
        self.closure = 1.0
        if self.check_lost(obs):
            return
        self.update_offset(obs)
        p, R = self.place_pose(0.905)
        if self.traj is None:
            self.make_traj(p, R, speed=0.3)
            self.settle = 0
        self.traj["p1"] = p
        if self.follow():
            err = self.servo(obs, p, R)
            self.settle += 1
            if (err < 0.012 and self.settle >= 3) or self.settle > 20:
                self.settle = 0
                self.start("lower")

    def s_lower(self, obs):
        self.closure = 1.0
        if self.check_lost(obs):
            return
        self.update_offset(obs)
        p, R = self.place_pose(PLACE_CUBE_Z)
        if self.traj is None:
            self.make_traj(p, R, speed=0.15)
            self.settle = 0
        self.traj["p1"] = p
        if self.follow():
            err = self.servo(obs, p, R)
            self.settle += 1
            R_now = np.array(obs["grasp_site_mat"]).reshape(3, 3)
            pos = np.array(obs["grasp_site_pos"]) + R_now @ self.off_local  # smoothed cube estimate
            over = np.all(np.abs(pos[:2] - self.bin) < 0.018)
            if (err < 0.01 and over and self.settle >= 4) or self.settle > 30:
                self.settle = 0
                self.place_p, self.place_R = p, R
                self.start("release")

    def s_release(self, obs):
        self.closure = max(0.0, self.closure - self.dt / 0.4)
        self.servo(obs, self.place_p, self.place_R, gain=0.0)
        if self.closure <= 0.0 and self.k > 16:
            self.start("done")

    def attempts_reset_offset(self):
        """Forget the integral correction before a retry and start from the model."""
        self.offset = np.zeros(3)
        self.start("rise")

    def s_done(self, obs):
        self.closure = 0.0
        if self.traj is None:
            p, R = self.fk(self.q_cmd)
            p = p - self.offset
            p[2] = SAFE_Z + 0.02
            self.make_traj(p, R, speed=0.2)
        self.follow()
        pos = self.blocks[self.target]["pos"]
        still = np.linalg.norm(obs["blocks"][self.target]["linvel"]) < 0.15
        if self.k > 40 and still and not self.in_bin(pos) and pos[2] > 0.75:
            self.attempts_reset_offset()
