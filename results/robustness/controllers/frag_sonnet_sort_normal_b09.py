import numpy as np
import mujoco

HALF_PI = np.pi / 2
COLORS = ("red", "green", "blue")


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rotmat(yaw):
    """Top-down hand: site x = heading, site y (out of palm) = down."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0.0, -s], [s, 0.0, c], [0.0, -1.0, 0.0]])


def hand_q(c):
    a = min(c, 0.5) / 0.5
    b = max(c - 0.5, 0.0) / 0.5
    return np.array([0, 0.25 - 0.75 * b, -0.4 * b, 1.5 * a, 0.4 * a, 1.5 * a, 0.4 * a])


class Controller:
    # grasp site height above the cube center / offset along hand x
    GRASP_DZ = (0.012, 0.018)
    GRASP_DX = ((0.0, 0.0), (-0.012, 0.3), (-0.025, 0.8))   # (offset, cost)
    PRE_H = 0.085
    CARRY_Z = 0.918
    RELEASE_Z = 0.868      # cube center height at release
    # elbow-out posture: keeps the upper arm clear of the torso
    REST = np.array([-0.18, -0.59, 1.39, -0.28, 0.23, 0.21, -1.01])

    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.lo = robot.arm_lower + 0.005
        self.hi = robot.arm_upper - 0.005
        self.target = task["target"]
        self.bin = np.array(robot.bin_xy[task["destination"]], float)
        self.phase = "plan"
        self.q = np.array(robot.home_arm, float)
        self.q_mid = None
        self.q_grasp = None
        self.rest = self.REST    # nullspace posture used by ik()
        self.tried = []          # (yaw, dx, dz) of earlier attempts
        self.dx, self.dz = 0.0, 0.012
        self.closure = 0.0
        self.sp = None          # cartesian setpoint
        self.yaw = None
        self.bias = np.zeros(3)  # integral correction for tracking error
        self.t_phase = 0.0
        self.attempts = 0
        self.cube_hist = []
        self.lost = 0
        m = self.m

        def geoms(*bodies):
            return [g for g in range(m.ngeom)
                    if m.body(m.geom_bodyid[g]).name in bodies and m.geom_contype[g]]

        self.hand_geoms = [g for g in range(m.ngeom)
                           if m.geom_contype[g] and ("right_hand" in m.body(m.geom_bodyid[g]).name
                                                     or "right_wrist" in m.body(m.geom_bodyid[g]).name)]
        self.torso_geoms = geoms("torso_link", "pelvis", "waist_roll_link")
        self.arm_geoms = geoms("right_shoulder_yaw_link", "right_elbow_link",
                               "right_wrist_roll_link", "right_wrist_pitch_link",
                               "right_wrist_yaw_link", "right_hand_thumb_2_link")
        self.bin_geoms = [g for g in range(m.ngeom)
                          if m.geom(g).name.startswith("bin_") and "wall" in m.geom(g).name]
        self.block_geom = {c: m.geom("block_" + c).id for c in COLORS}
        self.block_qadr = {c: m.jnt_qposadr[m.body("block_" + c).jntadr[0]] for c in COLORS}

    # ------------------------------------------------------------ kinematics
    def fk(self, q):
        d = self.d
        d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=12):
        q = q0.copy()
        m, d, sid = self.m, self.d, self.sid
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        adr = self.r.arm_dof_adr
        ep = er = 1.0
        for _ in range(iters):
            d.qpos[self.r.arm_qpos_adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            e_p = p - d.site_xpos[sid]
            Rc = d.site_xmat[sid].reshape(3, 3)
            e_r = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1])
                         + np.cross(Rc[:, 2], R[:, 2]))
            ep, er = np.linalg.norm(e_p), np.linalg.norm(e_r)
            mujoco.mj_jacSite(m, d, jp, jr, sid)
            J = np.vstack([jp[:, adr], 0.25 * jr[:, adr]])
            e = np.r_[e_p, 0.25 * e_r]
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            # nullspace: stay near the planned posture and away from joint limits
            push = np.maximum(0.0, self.lo + 0.15 - q) - np.maximum(0.0, q - self.hi + 0.15)
            null = (np.eye(7) - Ji @ J) @ (0.08 * (self.rest - q) + 0.3 * push)
            if ep < 3e-4 and er < 5e-3 and np.max(np.abs(null)) < 3e-3:
                break
            dq = Ji @ e + null
            q = np.clip(q + np.clip(dq, -0.25, 0.25), self.lo, self.hi)
        return q, ep, er

    # ------------------------------------------------------------ planning
    def clearance(self, q, c, obs):
        """Smallest distance between the hand and the other cubes / bin walls."""
        d = self.d
        d.qpos[self.r.arm_qpos_adr] = q
        d.qpos[self.r.hand_qpos_adr] = hand_q(c)
        for name, adr in self.block_qadr.items():
            d.qpos[adr:adr + 3] = obs["blocks"][name]["pos"]
            d.qpos[adr + 3:adr + 7] = obs["blocks"][name]["quat"]
        mujoco.mj_kinematics(self.m, d)
        best = 0.05
        ft = np.zeros(6)
        others = [g for name, g in self.block_geom.items() if name != self.target]
        for g in others + self.bin_geoms:
            for h in self.hand_geoms:
                best = min(best, mujoco.mj_geomDistance(self.m, d, h, g, best, ft))
        return best

    def torso_clearance(self, q):
        d = self.d
        d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.m, d)
        best = 0.05
        ft = np.zeros(6)
        for a in self.arm_geoms:
            for b in self.torso_geoms:
                best = min(best, mujoco.mj_geomDistance(self.m, d, a, b, best, ft))
        return best

    def grasp_point(self, cube, yaw, dx, dz):
        h = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        return cube + dx * h + np.array([0, 0, dz])

    def plan_grasp(self, obs):
        cube = np.array(obs["blocks"][self.target]["pos"])
        base = obs["blocks"][self.target]["yaw"]
        base = (base + np.pi / 4) % HALF_PI - np.pi / 4
        self.rest = self.REST
        aligned = [(base + k * HALF_PI, 0.0) for k in (0, 1, -1, 2)]
        best = self.search(obs, cube, aligned, None)
        if best[0] > 1.5:
            # every face-aligned grasp is blocked: also try slightly rotated ones
            # (closing the hand turns the cube into line)
            rotated = [(y + d, 1.0) for y, _ in aligned for d in (0.35, -0.35)]
            best = self.search(obs, cube, rotated, best)
        _, yaw, self.q_mid, self.dx, self.dz, self.q_grasp = best
        self.tried.append((yaw, self.dx, self.dz))
        return yaw

    def search(self, obs, cube, yaws, best):
        """Cheapest (cost, yaw, q_mid, dx, dz, q_grasp) over the given yaws."""
        cands = []
        self.rest = self.REST
        for yaw, extra in yaws:
            yaw = wrap(yaw)
            if not -2.0 < yaw < 2.0:
                continue
            R = rotmat(yaw)
            p = self.grasp_point(cube, yaw, 0.0, 0.012)
            q0, e0, r0 = self.ik(p + [0, 0, 0.14], R, self.REST.copy(), 120)
            q1, e1, r1 = self.ik(p + [0, 0, self.PRE_H], R, q0, 60)
            q2, e2, r2 = self.ik(p, R, q1, 60)
            margin = min(np.min(q2 - self.r.arm_lower), np.min(self.r.arm_upper - q2))
            path = [self.q + f * (q0 - self.q) for f in (0.2, 0.4, 0.6, 0.8)]
            torso = min(self.torso_clearance(q) for q in path + [q0, q1, q2])
            unreachable = max(e1, e2) > 0.008 or max(r1, r2) > 0.08
            cost = (100 * (e1 + e2) + 10 * (r1 + r2) + 20 * e0 + 2 * r0 + extra
                    + (20.0 if unreachable else 0.0)
                    + 200 * max(0.0, 0.015 - torso)
                    + 0.5 * abs(yaw - 0.4) + 10.0 * max(0.0, 0.15 - margin))
            cands.append((cost, yaw, q0, q2))
        cands.sort(key=lambda c: c[0])

        for cost0, yaw, q0, q2 in cands:
            R = rotmat(yaw)
            for dx, dx_cost in self.GRASP_DX:
                for dz in self.GRASP_DZ:
                    cost = cost0 + dx_cost + (0.3 if dz > 0.012 else 0.0)
                    for ty, tx, tz in self.tried:
                        if abs(wrap(yaw - ty)) < 0.2:
                            cost += 1.5 if (tx, tz) == (dx, dz) else 0.7
                    if best is not None and cost >= best[0]:
                        continue
                    p = self.grasp_point(cube, yaw, dx, dz)
                    qg, _, _ = self.ik(p, R, q2, 20)
                    # hand closing on the cube, then open hand on the way down
                    closing = min(self.clearance(qg, c, obs) for c in (0.12, 0.25, 0.35, 0.45))
                    cost += 300 * max(0.0, 0.01 - closing)
                    if best is not None and cost >= best[0]:
                        continue
                    qa, _, _ = self.ik(p + [0, 0, 0.04], R, qg, 20)
                    qb, _, _ = self.ik(p + [0, 0, self.PRE_H], R, qa, 20)
                    descent = min(self.clearance(q, 0.0, obs) for q in (qg, qa, qb))
                    cost += 600 * max(0.0, 0.01 - descent)
                    if best is None or cost < best[0]:
                        best = (cost, yaw, q0, dx, dz, qg)
        return best

    # ------------------------------------------------------------ motion
    def go(self, goal, yaw, speed):
        """Advance the cartesian setpoint toward the goal; True once there."""
        dt = self.r.control_dt
        dp = goal - self.sp
        n = np.linalg.norm(dp)
        v = min(speed, max(0.04, 4.0 * n))     # slow down near the goal
        step = v * dt
        if n > step:
            self.sp = self.sp + dp * step / n
        else:
            self.sp = goal.copy()
        dy = wrap(yaw - self.yaw)
        self.yaw = self.yaw + np.clip(dy, -1.8 * dt, 1.8 * dt)
        return n <= step and abs(dy) <= 1.8 * dt

    def set_phase(self, name, t):
        self.phase = name
        self.t_phase = t
        self.lost = 0

    # ------------------------------------------------------------ main
    def act(self, obs):
        t = obs["t"]
        cube = np.array(obs["blocks"][self.target]["pos"], float)
        vel = np.linalg.norm(obs["blocks"][self.target]["linvel"])
        pos = np.array(obs["grasp_site_pos"], float)
        mat = np.array(obs["grasp_site_mat"], float).reshape(3, 3)
        if self.sp is None:
            self.sp = pos.copy()
            self.yaw = np.arctan2(mat[1, 0], mat[0, 0])

        # smoothed cube position (filters sensing noise)
        if not self.cube_hist or np.linalg.norm(cube - self.cube_hist[-1][-1]) > 0.02:
            self.cube_hist = [[cube]]
        else:
            self.cube_hist = (self.cube_hist + [[cube]])[-12:]
        cube_f = np.mean([c[0] for c in self.cube_hist], axis=0)

        ph = self.phase
        age = t - self.t_phase
        integrate = False
        in_bin = (abs(cube[0] - self.bin[0]) < 0.05 and abs(cube[1] - self.bin[1]) < 0.05
                  and cube[2] < self.r.table_height + 0.05)

        if ph == "plan":
            if in_bin:
                self.ret = np.array([self.sp[0], self.sp[1], 0.95])
                self.set_phase("retract", t)
            else:
                self.grasp_yaw = self.plan_grasp(obs)
                self.attempts += 1
                # first move in joint space if the hand is still far away
                far = self.attempts == 1
                self.set_phase("swing" if far else "approach", t)
            ph = self.phase
            age = 0.0

        if ph == "swing":
            self.closure = 0.0
            dq = self.q_mid - self.q
            n = np.max(np.abs(dq))
            step = min(1.8, max(0.3, 5.0 * n)) * self.r.control_dt
            done = n <= step
            self.q = self.q_mid.copy() if done else self.q + dq * step / n
            p_des, R_des = self.fk(self.q)
            self.sp = p_des
            self.yaw = np.arctan2(R_des[1, 0], R_des[0, 0])
            if done:
                self.set_phase("approach", t)
            return np.r_[self.q, self.closure]

        if ph == "approach":
            goal = self.grasp_point(cube_f, self.grasp_yaw, self.dx, self.dz) + [0, 0, self.PRE_H]
            self.closure = 0.0
            # stay high until roughly above the cube
            if np.linalg.norm((goal - self.sp)[:2]) > 0.05:
                goal[2] = max(goal[2], min(self.sp[2] + 0.02, 0.93))
            done = self.go(goal, self.grasp_yaw, 0.35)
            if done:
                integrate = True
                if (np.linalg.norm((pos - goal)[:2]) < 0.01 and age > 0.3) or age > 3.0:
                    self.set_phase("descend", t)

        elif ph == "descend":
            goal = self.grasp_point(cube_f, self.grasp_yaw, self.dx, self.dz)
            done = self.go(goal, self.grasp_yaw, 0.15)
            integrate = True
            err = pos - goal
            if done and ((np.linalg.norm(err[:2]) < 0.006 and abs(err[2]) < 0.008) or age > 1.8):
                self.set_phase("close", t)

        elif ph == "close":
            self.closure = min(1.0, self.closure + self.r.control_dt / 0.7)
            if age > 1.0:
                self.set_phase("lift", t)
                self.lift_goal = np.array([self.sp[0], self.sp[1], self.CARRY_Z])

        elif ph == "lift":
            self.closure = 1.0
            done = self.go(self.lift_goal, self.yaw, 0.2)
            held = np.linalg.norm(cube - pos) < 0.055
            if (done or pos[2] > self.CARRY_Z - 0.02) and held and cube[2] > self.r.table_height + 0.075:
                self.set_phase("carry", t)
            elif age > 1.8 or (age > 0.6 and not held):
                self.set_phase("recover", t)

        elif ph in ("carry", "lower"):
            self.closure = 1.0
            off = mat.T @ (cube - pos)          # cube in the hand frame
            yaw_goal = 0.4 if self.task["destination"] == "left" else 0.0
            off_w = rotmat(self.yaw) @ off
            z = self.CARRY_Z if ph == "carry" else self.RELEASE_Z
            goal = np.array([self.bin[0], self.bin[1], z]) - off_w
            if ph == "carry":
                done = self.go(goal, yaw_goal, 0.3)
                if done:
                    integrate = True
                    if (np.linalg.norm(cube[:2] - self.bin) < 0.018 and age > 0.3) or age > 4.0:
                        self.set_phase("lower", t)
            else:
                done = self.go(goal, yaw_goal, 0.12)
                integrate = True
                err = np.linalg.norm(cube[:2] - self.bin)
                if done and ((err < 0.012 and abs(cube[2] - z) < 0.012) or age > 2.0):
                    self.set_phase("release", t)
            # dropped on the way? (needs several samples, to ignore noise)
            self.lost = self.lost + 1 if np.linalg.norm(cube - pos) > 0.065 else 0
            if self.lost >= 3:
                self.set_phase("recover", t)

        elif ph == "release":
            self.closure = max(0.0, self.closure - self.r.control_dt / 0.6)
            if self.closure <= 0.0 and age > 0.8:
                self.ret = np.array([self.sp[0], self.sp[1], 0.95])
                self.set_phase("retract", t)

        elif ph == "retract":
            self.closure = 0.0
            self.go(self.ret, self.yaw, 0.2)
            if age > 1.5 and not in_bin and vel < 0.03:
                self.bias[:] = 0
                self.set_phase("plan", t)

        elif ph == "recover":
            # open and move straight up, then try again
            if age <= self.r.control_dt * 1.5:
                self.rec = np.array([self.sp[0], self.sp[1], max(self.sp[2] + 0.04, 0.92)])
            self.closure = max(0.0, self.closure - self.r.control_dt / 0.4)
            done = self.go(self.rec, self.yaw, 0.25) if hasattr(self, "rec") else True
            if age > 0.2 and done and self.closure <= 0.0 and (vel < 0.03 or age > 2.5):
                self.bias[:] = 0
                self.set_phase("plan", t)

        # follow the planned posture while grasping, the default one otherwise
        if ph in ("approach", "descend", "close", "lift") and self.q_grasp is not None:
            self.rest = self.q_grasp
        else:
            self.rest = self.REST

        if integrate:
            self.bias = np.clip(self.bias + 0.12 * (self.sp - pos), -0.035, 0.035)

        q_des, _, _ = self.ik(self.sp + self.bias, rotmat(self.yaw), self.q, 10)
        lim = self.r.max_joint_speed * self.r.control_dt
        self.q = self.q + np.clip(q_des - self.q, -lim, lim)
        return np.r_[self.q, self.closure]
