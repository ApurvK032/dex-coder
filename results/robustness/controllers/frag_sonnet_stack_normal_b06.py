import numpy as np
import mujoco

COLORS = ("red", "green", "blue")
HALF = 0.025
PITCHES = (0.22, 0.4)    # nose-down tilts of the hand (lifts the thumb behind the cube)
GRASP_DX = 0.004         # cube sits this far toward the fingers from the grasp site
GRASP_DZ = 0.012         # grasp site height above cube centre
CLOSE_T = 1.0            # seconds to close the hand
Q_PREF = np.array([0.3, -0.6, 0.0, 0.0, 0.0, 0.0, 0.0])  # elbow kept away from the torso


def quat2mat(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def rotvec(R):
    """Rotation vector of a rotation matrix."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def expmap(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def hand_rot(yaw, pitch):
    """Grasp-site frame for a palm-down hand: x (fingers) at heading yaw, y (out of palm) down."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    x = np.array([cy * cp, sy * cp, -sp])
    y = np.array([-cy * sp, -sy * sp, -cp])
    return np.column_stack([x, y, np.cross(x, y)])


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.m = robot.model
        self.d = mujoco.MjData(robot.model)
        self.d.qpos[:] = self.m.qpos0
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
        self.target = task["target"]
        self.dest = task["destination"]
        self.dt = robot.control_dt
        self.lo = np.asarray(robot.arm_lower)
        self.hi = np.asarray(robot.arm_upper)
        self.table = robot.table_height

        self.state = "plan"
        self.last_state = None
        self.t_state = 0.0
        self.q_ref = None         # IK solution for the virtual pose
        self.bias = np.zeros(7)   # integral correction for servo error
        self.p_cmd = None
        self.R_cmd = None
        self.closure = 0.0
        self.pos = {}             # filtered cube positions
        self.yaw = 0.0
        self.pitch = PITCHES[0]
        self.place_yaw = 0.0
        self.excluded = []        # grasp headings that got the arm stuck or failed
        self.stuck = 0.0
        for g in range(self.m.ngeom):   # safety margin around the bins when planning
            if self.m.body(self.m.geom_bodyid[g]).name.startswith("bin_"):
                self.m.geom_margin[g] = 0.012

    # ------------------------------------------------------------ kinematics
    def ik(self, p, R, q0, iters=15):
        q = q0.copy()
        m, d, adr, dof = self.m, self.d, self.r.arm_qpos_adr, self.r.arm_dof_adr
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            Rc = d.site_xmat[self.sid].reshape(3, 3)
            ep = p - d.site_xpos[self.sid]
            er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1])
                        + np.cross(Rc[:, 2], R[:, 2]))
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.vstack([jp[:, dof], 0.3 * jr[:, dof]])
            e = np.r_[ep, 0.3 * er]
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            null = (np.eye(7) - Jp @ J) @ (0.05 * (Q_PREF - q))
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 3e-3 and np.linalg.norm(null) < 2e-3:
                break
            q = np.clip(q + np.clip(Jp @ e + null, -0.15, 0.15), self.lo, self.hi)
        d.qpos[adr] = q
        mujoco.mj_kinematics(m, d)
        Rc = d.site_xmat[self.sid].reshape(3, 3)
        err = np.linalg.norm(p - d.site_xpos[self.sid]) + 0.05 * np.linalg.norm(rotvec(R @ Rc.T))
        return q, err

    def collides(self, q, curls=(0.0,)):
        """Arm or hand touching the body or table, or close to a bin (cubes are ignored)."""
        m, d = self.m, self.d
        d.qpos[self.r.arm_qpos_adr] = q
        for u in curls:   # finger flexion: 0 open, 1 fully curled
            d.qpos[self.r.hand_qpos_adr] = [0, 0.25, 0, 1.5 * u, 0.4 * u, 1.5 * u, 0.4 * u]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_collision(m, d)
            for c in d.contact:
                names = m.body(m.geom_bodyid[c.geom1]).name + "|" + m.body(m.geom_bodyid[c.geom2]).name
                if "block" in names or (c.dist > -0.001 and "bin_" not in names):
                    continue
                if any(k in names for k in ("right_shoulder", "right_elbow", "right_wrist", "right_hand")):
                    return True
        return False

    def path_cost(self, p0, R0, legs, q):
        """Follow a path with warm-started IK, as at run time, and rate it.

        legs: list of (position, rotation, number of steps, curls to collision-check at the end).
        Returns (cost, joint angles at the end).
        """
        cost = 0.0
        for p1, R1, n, curls in legs:
            w = rotvec(R1 @ R0.T)
            for i in range(1, n + 1):
                a = i / n
                qn, e = self.ik(p0 + a * (p1 - p0), expmap(w * a) @ R0, q, 15 if i < n else 30)
                cost += 0.15 * max(0.0, np.max(np.abs(qn - q)) - 0.6)
                q = qn
                if i < n:
                    cost += 1.0 * max(0.0, e - 0.02)
                if i == n // 2 and self.collides(q):
                    cost += 0.3
            if curls:
                cost += 4.0 * max(0.0, e - 0.004)
                margin = np.min(np.minimum(q - self.lo, self.hi - q))
                cost += 0.2 * max(0.0, 0.15 - margin)
                if self.collides(q, curls):
                    cost += 0.3
            p0, R0 = p1, R1
        return cost, q

    # ------------------------------------------------------------ planning
    def plan_grasp(self, obs):
        """Choose the hand heading (one of the cube's 4 face directions), tilt and placing heading."""
        b = obs["blocks"][self.target]
        p = self.pos[self.target]
        Rb = quat2mat(b["quat"])
        # heading of the cube's horizontal axis
        axes = [Rb[:, i] for i in range(3)]
        axes.sort(key=lambda a: abs(a[2]))
        base = np.arctan2(axes[0][1], axes[0][0])
        best = None
        for k, pitch, skew in ((k, pitch, skew) for skew in (0.0, 0.3, -0.3)
                               for k in range(-4, 5) for pitch in PITCHES):
            yaw = base + k * np.pi / 2 + skew
            if not -1.3 <= yaw <= 1.7:
                continue
            fwd = np.array([np.cos(yaw), np.sin(yaw)])
            side = np.array([-np.sin(yaw), np.cos(yaw)])
            cost = 0.012 * (yaw - 0.2) ** 2 / 0.3 + 0.03 * (pitch - PITCHES[0]) + 0.2 * abs(skew)
            for c in COLORS:
                if c == self.target:
                    continue
                rel = self.pos[c] - p
                if rel[2] < -0.03 or np.linalg.norm(rel[:2]) > 0.2:
                    continue
                u, v = rel[:2] @ fwd, rel[:2] @ side
                # thumb region behind the cube
                over_t = min(u - (-0.10), -0.015 - u, 0.05 - abs(v))
                # region swept by the closing fingers in front
                over_f = min(u - 0.015, 0.125 - u, 0.075 - abs(v))
                cost += 3.0 * max(0.0, over_t) + 1.5 * max(0.0, over_f)
            for bad in self.excluded:
                if abs(bad - yaw) < 0.25:
                    cost += 0.05
            if best is not None and cost >= best[0]:
                continue
            R = hand_rot(yaw, pitch)
            g = p + np.array([0, 0, GRASP_DZ]) - GRASP_DX * np.array([fwd[0], fwd[1], 0])
            above_g = np.array([g[0], g[1], max(g[2] + 0.09, 0.90)])
            c_g, q_g = self.path_cost(self.p_cmd, self.R_cmd, [(above_g, R, 8, (0.0,)),
                                                               (g, R, 3, (0.0, 0.2, 0.45))], self.q_ref)
            cost += c_g
            if best is not None and cost >= best[0]:
                continue
            # heading for the placement: as close to the grasp heading as works smoothly
            pbest = None
            for dyaw in (0.0, 0.35, -0.35, 0.7, -0.7, 1.05, -1.05, 1.4, -1.4):
                py = yaw + dyaw
                if not -1.3 <= py <= 1.7:
                    continue
                c_p = self.carry_cost(g, R, hand_rot(py, pitch), py, q_g) + 0.015 * abs(dyaw)
                if pbest is None or c_p < pbest[0]:
                    pbest = (c_p, py)
                if c_p < 0.025:
                    break
            cost += pbest[0]
            if best is None or cost < best[0]:
                best = (cost, yaw, pitch, pbest[1])
            if best[0] < 0.01:
                break
        cost, self.yaw, self.pitch, self.place_yaw = best
        # no clean grasp (typically a bin just ahead): approach with fingers partly curled to shorten reach
        self.pre = 0.25 if cost > 0.2 else 0.0

    def carry_cost(self, g, R_from, R_to, yaw_to, q):
        """Rate the lift, carry and lowering motion for one placing heading."""
        fwd = np.array([np.cos(yaw_to), np.sin(yaw_to), 0])
        start = np.array([g[0], g[1], 0.93])
        end = self.pos[self.dest] + np.array([0, 0, 2 * HALF + GRASP_DZ]) - GRASP_DX * fwd
        return self.path_cost(g, R_from, [(start, R_from, 2, ()),
                                          (end + [0, 0, 0.055], R_to, 6, (0.0,)),
                                          (end, R_to, 2, (0.0,))], q)[0]

    # ------------------------------------------------------------ motion
    def move(self, p_goal, R_goal, speed, wspeed=1.8):
        """Advance the virtual pose toward the goal; return True once it has arrived."""
        d = p_goal - self.p_cmd
        n = np.linalg.norm(d)
        step = speed * self.dt
        self.p_cmd = p_goal.copy() if n <= step else self.p_cmd + d * step / n
        w = rotvec(R_goal @ self.R_cmd.T)
        a = np.linalg.norm(w)
        wstep = wspeed * self.dt
        self.R_cmd = R_goal.copy() if a <= wstep else expmap(w * wstep / a) @ self.R_cmd
        return n <= step and a <= wstep

    def goto(self, state):
        self.state = state
        self.t_state = 0.0

    # ------------------------------------------------------------ main
    def act(self, obs):
        sp = np.array(obs["grasp_site_pos"], float)
        sm = np.array(obs["grasp_site_mat"], float).reshape(3, 3)
        qm = np.array(obs["qpos"][:7], float)
        blocks = obs["blocks"]
        for c in COLORS:
            z = np.array(blocks[c]["pos"], float)
            if c not in self.pos or np.linalg.norm(z - self.pos[c]) > 0.012:
                self.pos[c] = z
            else:
                self.pos[c] = self.pos[c] + 0.35 * (z - self.pos[c])
        if self.q_ref is None:
            self.q_ref = np.array(obs["arm_target"], float)
            self.p_cmd = sp.copy()
            self.R_cmd = sm.copy()

        tp = self.pos[self.target]
        dp = self.pos[self.dest]
        self.t_state += self.dt
        moving_slow = False

        if self.state == "plan":
            self.plan_grasp(obs)
            self.goto("approach")
        s = self.state

        fwd = np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0])
        Rg = hand_rot(self.yaw, self.pitch)
        grasp_pt = tp + np.array([0, 0, GRASP_DZ]) - GRASP_DX * fwd
        place_c = dp + np.array([0, 0, 2 * HALF])   # desired centre of the carried cube

        if s == "approach":
            goal = grasp_pt + [0, 0, 0.09]
            goal[2] = max(goal[2], 0.90)
            arrived = self.move(goal, Rg, 0.35)
            self.closure = self.pre
            if arrived and (np.linalg.norm(sp - goal) < 0.012 or self.t_state > 3.0):
                self.goto("descend")

        elif s == "descend":
            # stay above until laterally aligned
            lat = np.linalg.norm((sp - grasp_pt)[:2])
            goal = grasp_pt.copy()
            if lat > 0.012 and sp[2] > tp[2] + 0.05 and self.t_state < 1.5:
                goal[2] = max(goal[2], tp[2] + 0.07)
            arrived = self.move(goal, Rg, 0.14)
            moving_slow = True
            if arrived and self.t_state > 0.4 and (np.linalg.norm(sp - grasp_pt) < 0.008 or self.t_state > 2.5):
                self.goto("close")
                self.close_pose = goal.copy()
                self.z0 = tp[2]

        elif s == "close":
            self.move(self.close_pose, Rg, 0.05)
            self.closure = min(1.0, self.closure + self.dt / CLOSE_T)
            if self.t_state > CLOSE_T + 0.35:
                self.goto("lift")

        elif s == "lift":
            goal = self.close_pose.copy()
            goal[2] = 0.93
            arrived = self.move(goal, Rg, 0.22)
            self.closure = 1.0
            if self.t_state > 0.4 and (tp[2] - self.z0 < 0.25 * max(0.0, sp[2] - self.close_pose[2] - 0.02)
                                       or np.linalg.norm(tp - sp) > 0.06):
                self.excluded.append(self.yaw)
                self.goto("abort")
            elif arrived and (sp[2] > 0.905 or self.t_state > 2.0):
                self.goto("carry")
                self.rel = sm.T @ (np.array(blocks[self.target]["pos"]) - sp)

        elif s in ("carry", "lower"):
            Rb = quat2mat(blocks[self.target]["quat"])
            rel_now = sm.T @ (tp - sp)
            if np.linalg.norm(rel_now - self.rel) > 0.035:
                self.goto("abort")
            else:
                self.rel = self.rel + 0.1 * (rel_now - self.rel)
                if s == "carry":
                    # level the cube (rotate the hand by the cube's tilt), then turn to the placing heading
                    up = max((Rb[:, i] * sgn for i in range(3) for sgn in (1, -1)), key=lambda a: a[2])
                    axis = np.cross(up, [0, 0, 1.0])
                    n = np.linalg.norm(axis)
                    C = np.eye(3)
                    if n > 0.02:
                        C = expmap(axis / n * min(np.arcsin(min(n, 1.0)), 0.5))
                    R_level = C @ sm
                    heading = np.arctan2(R_level[1, 0], R_level[0, 0])
                    R_des = expmap(np.array([0, 0, self.place_yaw - heading])) @ R_level
                    if self.t_state <= 1.5 * self.dt:
                        self.R_place = R_des
                    elif np.linalg.norm(self.R_cmd - self.R_place) < 0.03:
                        self.R_place = expmap(0.06 * rotvec(R_des @ self.R_place.T)) @ self.R_place
                off = self.R_cmd @ self.rel
                if s == "carry":
                    goal = place_c - off + [0, 0, 0.055]
                    arrived = self.move(goal, self.R_place, 0.22, 1.2)
                    err = np.linalg.norm((tp - place_c)[:2])
                    moving_slow = arrived
                    if arrived and self.t_state > 0.6 and (err < 0.008 or self.t_state > 4.0):
                        self.goto("lower")
                        self.depth = 0.055
                        self.trim = np.zeros(3)
                else:
                    moving_slow = True
                    e = place_c - tp
                    lat = np.linalg.norm(e[:2])
                    self.trim[:2] = np.clip(self.trim[:2] + 0.06 * e[:2], -0.04, 0.04)
                    if lat < 0.008 or self.depth > 0.025:
                        self.depth = max(-0.008, self.depth - 0.06 * self.dt)
                    goal = place_c - off + self.trim + [0, 0, self.depth]
                    self.move(goal, self.R_place, 0.1, 0.5)
                    vz = abs(blocks[self.target]["linvel"][2])
                    resting = e[2] > -0.004 and vz < 0.02 and lat < 0.015 and self.depth < -0.004
                    if resting or self.t_state > 4.0:
                        self.goto("open")
                        self.open_p = self.p_cmd.copy()
                        self.open_R = self.R_cmd.copy()

        elif s == "open":
            self.move(self.open_p, self.open_R, 0.05)
            self.closure = max(0.0, self.closure - self.dt / 0.7)
            if self.t_state > 0.9:
                self.goto("retract")
                self.ret_p = self.open_p + np.array([0, 0, 0.09]) - 0.015 * fwd
                self.ret_p[2] = max(self.ret_p[2], dp[2] + 0.12)

        elif s == "retract":
            self.closure = 0.0
            arrived = self.move(self.ret_p, self.open_R, 0.12)
            if arrived and self.t_state > 1.0:
                self.goto("check")

        elif s == "check":
            self.move(self.ret_p, self.open_R, 0.1)
            e = tp - place_c
            ok = np.linalg.norm(e[:2]) < 0.019 and abs(e[2]) < 0.01
            if not ok and self.t_state > 1.0 and np.linalg.norm(blocks[self.target]["linvel"]) < 0.03:
                self.goto("plan")

        elif s == "abort":
            # open where we are, then go straight up and try again
            if self.t_state <= self.dt * 1.5:
                self.abort_p = sp.copy()
                self.abort_R = sm.copy()
            self.closure = max(0.0, self.closure - self.dt / 0.4)
            goal = self.abort_p.copy()
            if self.t_state > 0.4:
                goal[2] = max(goal[2] + 0.1, 0.92)
            self.move(goal, self.abort_R, 0.2)
            if self.t_state > 1.3:
                self.goto("plan")

        # a blocked arm (large persistent tracking error): try another way
        if self.state in ("approach", "descend", "carry", "lower") and np.linalg.norm(sp - self.p_cmd) > 0.06:
            self.stuck += self.dt
            if self.stuck > 0.8:
                self.excluded.append(self.yaw)
                self.stuck = 0.0
                self.goto("abort")
        else:
            self.stuck = 0.0

        # inverse kinematics plus integral correction of the servo error
        q_new, _ = self.ik(self.p_cmd, self.R_cmd, self.q_ref)
        self.q_ref = self.q_ref + np.clip(q_new - self.q_ref, -0.075, 0.075)
        gain = 0.08 if moving_slow or s in ("close", "open", "check") else 0.03
        self.bias = np.clip(self.bias + gain * (self.q_ref - qm), -0.2, 0.2)
        if self.last_state != self.state:
            print(f"t={obs['t']:.2f} {self.state} yaw={self.yaw:.2f}/{self.place_yaw:.2f} p={self.pitch} "
                  f"err={np.linalg.norm(sp - self.p_cmd):.3f} c-d={np.round(tp - dp, 3)}")
            self.last_state = self.state
        return np.r_[np.clip(self.q_ref + self.bias, self.lo, self.hi), self.closure]
