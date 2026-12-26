
import numpy as np
import mujoco

UP = np.array([0.0, 0.0, 1.0])


def wrap(a, period=2 * np.pi):
    return (a + period / 2) % period - period / 2


def rot_from_vec(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def vec_from_rot(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(w)
    if s < 1e-9:
        return np.zeros(3)
    return w / s * a


def grasp_R(psi, tilt):
    ct, st, c, s = np.cos(tilt), np.sin(tilt), np.cos(psi), np.sin(psi)
    x = np.array([c * ct, s * ct, -st])
    y = np.array([-c * st, -s * st, -ct])
    return np.column_stack([x, y, np.cross(x, y)])


def quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


class Controller:
    OFF_X = 0.0      # grasp offset along the finger direction
    OFF_Z = 0.001    # grasp height above cube center
    GRIP = 0.75      # closure used to hold the cube
    SPEED = 0.75     # transport speed factor
    LIFT = 0.905     # grasp-site height for carrying
    OFF_S = -0.003   # grasp offset across the fingers (toward the middle finger side if < 0)
    TILT = 20        # preferred downward pitch of the fingers (deg)

    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.lo = robot.arm_lower
        self.hi = robot.arm_upper
        self.dt = robot.control_dt
        self.target = task["target"]
        self.dest = task["destination"]
        self.gen = None
        self.obs = None
        self.q_des = np.array(robot.home_arm, float)
        self.integ = np.zeros(7)
        self.closure = 0.0
        self.p_des, self.R_des = self.fk(self.q_des)
        self.setup_geoms()
        self.hist = {}

    # ---------------- kinematics ----------------
    def fk(self, q):
        self.d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=100):
        q = np.array(q0, float)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        lo, hi = self.lo + 0.02, self.hi - 0.02
        for _ in range(iters):
            self.d.qpos[self.r.arm_qpos_adr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            ep = p - self.d.site_xpos[self.sid]
            Rc = self.d.site_xmat[self.sid].reshape(3, 3)
            er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
            if ep @ ep < 4e-8 and er @ er < 4e-6:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.r.arm_dof_adr], 0.3 * jr[:, self.r.arm_dof_adr]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.r_[ep, 0.3 * er])
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, lo, hi)
        self.d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        ep = np.linalg.norm(p - self.d.site_xpos[self.sid])
        Rc = self.d.site_xmat[self.sid].reshape(3, 3)
        er = np.linalg.norm(vec_from_rot(R @ Rc.T))
        return q, ep, er

    # ---------------- primitives ----------------
    def command(self):
        """Joint command with integral compensation of servo error."""
        err = self.q_des - self.obs["qpos"][:7]
        # only integrate small errors (steady state), not motion lag
        self.integ = np.clip(self.integ + 0.08 * np.clip(err, -0.05, 0.05), -0.15, 0.15)
        return np.r_[self.q_des + self.integ, self.closure]

    def hold(self, duration):
        for _ in range(max(1, int(round(duration / self.dt)))):
            yield self.command()

    def move_joint(self, q_goal, duration=None):
        q0 = self.q_des.copy()
        if duration is None:
            duration = max(0.4, np.abs(q_goal - q0).max() / 1.1)
        n = max(1, int(round(duration / self.dt)))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.q_des = q0 + s * (q_goal - q0)
            yield self.command()
        self.p_des, self.R_des = self.fk(self.q_des)

    def move_cart(self, p, R, speed=0.2, wspeed=1.5, min_t=0.2, closure=None):
        p0, R0 = self.p_des.copy(), self.R_des.copy()
        c0 = self.closure
        w = vec_from_rot(R @ R0.T)
        duration = max(min_t, 1.3 * np.linalg.norm(p - p0) / speed, 1.3 * np.linalg.norm(w) / wspeed)
        n = max(1, int(round(duration / self.dt)))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.p_des = p0 + s * (p - p0)
            self.R_des = rot_from_vec(s * w) @ R0
            self.q_des = self.ik(self.p_des, self.R_des, self.q_des, 20)[0]
            if closure is not None:
                self.closure = c0 + (i / n) * (closure - c0)
            yield self.command()

    def ramp_closure(self, c, duration):
        c0 = self.closure
        n = max(1, int(round(duration / self.dt)))
        for i in range(1, n + 1):
            self.closure = c0 + i / n * (c - c0)
            yield self.command()

    # ---------------- state helpers ----------------
    def record(self):
        """Short history of the observations, to average out sensing noise."""
        sm = np.array(self.obs["grasp_site_mat"], float)
        sp = np.array(self.obs["grasp_site_pos"], float)
        for name, b in self.obs["blocks"].items():
            p = np.array(b["pos"], float)
            R = quat_mat(b["quat"])
            h = self.hist.setdefault(name, [])
            if h and np.linalg.norm(p - h[-1][0]) > 0.02:
                h.clear()
            h.append((p, R, sm.T @ (p - sp), sm.T @ R))
            del h[:-6]

    @staticmethod
    def mean_rot(mats):
        u, _, vt = np.linalg.svd(np.sum(mats, axis=0))
        return u @ vt

    def bpos(self, name):
        return np.mean([h[0] for h in self.hist[name]], axis=0)

    def bmat(self, name):
        return self.mean_rot([h[1] for h in self.hist[name]])

    def held_pose(self):
        """Target cube pose in the hand frame (constant while rigidly held, so averaging has no lag)."""
        h = self.hist[self.target]
        return np.mean([x[2] for x in h], axis=0), self.mean_rot([x[3] for x in h])

    def byaw(self, name):
        """Yaw of a cube's horizontal faces (mod 90 deg), whatever face is up."""
        R = self.bmat(name)
        up = int(np.argmax(np.abs(R[2])))
        a = R[:, (up + 1) % 3]
        return np.arctan2(a[1], a[0])

    def stacked(self):
        a, b = self.bpos(self.target), self.bpos(self.dest)
        return np.linalg.norm(a[:2] - b[:2]) < 0.021 and abs(a[2] - b[2] - 0.05) < 0.012

    # ---------------- planning ----------------
    def hand_q(self, c):
        xs = [0.0, 0.25, 0.5, 0.75, 1.0]
        tab = np.array([[0, .25, 0, 0, 0, 0, 0], [0, .25, 0, .75, .2, .75, .2], [0, .25, 0, 1.5, .4, 1.5, .4],
                        [0, -.12, -.2, 1.5, .4, 1.5, .4], [0, -.5, -.4, 1.5, .4, 1.5, .4]])
        return np.array([np.interp(c, xs, tab[:, j]) for j in range(7)])

    def clearance_penalty(self, q, closure):
        """How far (m) the hand/forearm at arm pose q intrudes on the margins around obstacles."""
        m, d = self.m, self.d
        d.qpos[self.r.arm_qpos_adr] = q
        d.qpos[self.r.hand_qpos_adr] = self.hand_q(closure)
        mujoco.mj_kinematics(m, d)
        pen = 0.0
        ft = np.zeros(6)
        for g in self.hand_geoms:
            for o, mg in self.obstacles:
                if np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[o]) > m.geom_rbound[g] + m.geom_rbound[o] + mg:
                    continue
                dist = mujoco.mj_geomDistance(m, d, g, o, mg + 0.001, ft)
                pen = max(pen, mg - dist)
        return pen

    def setup_geoms(self):
        m = self.m
        self.hand_geoms, self.obstacles = [], []
        for i in range(m.ngeom):
            if not (m.geom_contype[i] or m.geom_conaffinity[i]):
                continue
            body = m.body(m.geom_bodyid[i]).name
            if body.startswith("right_hand") or body.startswith("right_wrist") or body == "right_elbow_link":
                self.hand_geoms.append(i)
            elif body.startswith("bin_"):
                self.obstacles.append((i, 0.012))
            elif body.startswith("block_") and body != "block_" + self.target:
                self.obstacles.append((i, 0.012))
            elif body == "table":
                self.obstacles.append((i, -0.001))

    def plan_grasp(self, attempt):
        c = self.bpos(self.target)
        yaw = self.byaw(self.target)
        self.d.qpos[:] = self.obs["kin"].qpos
        T = self.TILT
        stages = [[(dy, t) for dy in (0,) for t in (T, T - 10, T + 10)],
                  [(dy, t) for dy in (0, -20, 20) for t in (T, T - 20, T + 10, T + 20) if dy or t == T - 20 or t == T + 20]]
        cands = []
        for stage in stages:
            for k in range(-2, 3):
                for dy, tilt_deg in stage:
                    psi = wrap(yaw + k * np.pi / 2 + np.radians(dy))
                    if not (np.radians(-135) <= psi <= np.radians(140)):
                        continue
                    R = grasp_R(psi, np.radians(tilt_deg))
                    g = c + (self.OFF_X * np.array([np.cos(psi), np.sin(psi), 0])
                             + self.OFF_S * np.array([-np.sin(psi), np.cos(psi), 0]))
                    g[2] = max(c[2], 0.803) + self.OFF_Z
                    q1, ep1, er1 = self.ik(g + 0.1 * UP, R, self.r.home_arm, 100)
                    qm, _, _ = self.ik(g + 0.04 * UP, R, q1, 40)
                    q2, ep2, er2 = self.ik(g, R, qm, 40)
                    err = ep2 + 0.05 * er2 + 0.2 * (ep1 + 0.05 * er1)
                    if err > 0.015:
                        continue
                    margin = np.min(np.r_[q2 - self.lo, self.hi - q2])
                    score = 300 * max(0, err - 0.002) + 0.1 * abs(tilt_deg - T) / 10 + 0.3 * abs(np.radians(dy))
                    score += 0.1 * abs(psi - np.radians(20)) + 0.3 * max(0, 0.15 - margin)
                    pen = 0.0
                    for q, cl in ((q2, 0.0), (q2, 0.2), (q2, 0.35), (qm, 0.0)):
                        pen += self.clearance_penalty(q, cl)
                    score += 300 * pen
                    cands.append((score, psi, np.radians(tilt_deg), q1, g, pen))
            if cands and min(t[5] for t in cands) < 0.001:
                break
        cands.sort(key=lambda t: t[0])
        if not cands:
            psi = wrap(yaw, np.pi / 2)
            return 99.0, psi, np.radians(T), self.ik(c + 0.1 * UP, grasp_R(psi, np.radians(T)), self.r.home_arm)[0], c.copy(), 0.0
        if attempt:
            good = [t for t in cands if t[0] < cands[0][0] + 1.0]
            return good[attempt % min(3, len(good))]
        return cands[0]

    # ---------------- task ----------------
    def run(self):
        yield from self.hold(0.08)
        attempt = 0
        while True:
            yield from self.pick_and_place(attempt)
            attempt += 1
            # once stacked, stay clear; retry only if it stays undone for a while
            bad = 0 if self.stacked() else 100
            while bad < 25:
                yield self.command()
                bad = 0 if self.stacked() else bad + 1

    def pick_and_place(self, attempt):
        score, psi, tilt, q_pre, g, pen = self.plan_grasp(attempt)
        R = grasp_R(psi, tilt)
        c = self.bpos(self.target)
        print(f"t={self.obs['t']:.2f} grasp psi={np.degrees(psi):.0f} tilt={np.degrees(tilt):.0f} score={score:.3f} cube={c.round(3)} pen={pen:.3f}")
        if self.closure > 0.05:
            yield from self.ramp_closure(0.0, 0.4)
        if attempt and self.p_des[2] < 0.93:
            up = self.p_des.copy()
            up[2] = 0.94
            yield from self.move_cart(up, self.R_des, 0.25)
        # joint-space motion to a solution found from the home pose: cannot get stuck in IK
        yield from self.move_joint(q_pre)
        yield from self.hold(0.2)
        g = g + (self.bpos(self.target) - c) * np.array([1, 1, 0])
        yield from self.move_cart(g + 0.04 * UP, R, 0.2)
        yield from self.move_cart(g, R, 0.1)
        yield from self.hold(0.2)
        print(f"t={self.obs['t']:.2f} at grasp: site err={(self.obs['grasp_site_pos'] - g).round(4)} cube={self.bpos(self.target).round(3)}")
        yield from self.ramp_closure(self.GRIP, 0.8)
        yield from self.hold(0.2)
        rel = self.obs["grasp_site_mat"].T @ (self.bpos(self.target) - self.obs["grasp_site_pos"])
        print(f"t={self.obs['t']:.2f} closed: rel={rel.round(4)} q_hand={self.obs['qpos'][7:].round(2)}")
        # lift
        lift = self.p_des.copy()
        lift[2] = self.LIFT
        yield from self.move_cart(lift, R, 0.2)
        yield from self.hold(0.1)
        sm = self.obs["grasp_site_mat"]
        rel = sm.T @ (self.bpos(self.target) - self.obs["grasp_site_pos"])
        up_axis = self.bmat(self.target)
        tiltc = np.degrees(np.arccos(min(1, np.abs(up_axis[2]).max())))
        print(f"t={self.obs['t']:.2f} lifted: cube={self.bpos(self.target).round(3)} rel={rel.round(4)} cube tilt={tiltc:.1f}")
        if not self.holding():
            print("grasp failed")
            return
        yield from self.place()

    def holding(self):
        d = np.linalg.norm(self.held_pose()[0])
        return d < 0.05 and self.obs["blocks"][self.target]["pos"][2] > 0.835

    def cube_correction(self, goal_pos, yaw_goal, quarter=0):
        """New desired site pose that puts the held cube at goal_pos, level."""
        sm = self.obs["grasp_site_mat"]
        rel, R_rel = self.held_pose()
        Rc = sm @ R_rel
        up = int(np.argmax(np.abs(Rc[2])))
        n = Rc[:, up] * np.sign(Rc[2, up])
        axis = np.cross(n, UP)
        s = np.linalg.norm(axis)
        Rlev = rot_from_vec(axis / s * np.arcsin(min(1, s))) if s > 1e-6 else np.eye(3)
        a = Rlev @ Rc[:, (up + 1) % 3]
        dyaw = wrap(yaw_goal - np.arctan2(a[1], a[0]), np.pi / 2)
        Rcorr = rot_from_vec((dyaw + quarter * np.pi / 2) * UP) @ Rlev
        R_new = Rcorr @ sm
        p_new = goal_pos - R_new @ rel
        return p_new, R_new

    def place(self):
        d = self.bpos(self.dest)
        yaw_goal = self.byaw(self.dest)
        # hover
        goal = d + 0.085 * UP
        # the cube is 4-fold symmetric: pick a reachable quarter turn with the least rotation
        best = None
        for quarter in (0, 1, -1, 2):
            p, R = self.cube_correction(goal, yaw_goal, quarter)
            q, ep, er = self.ik(p, R, self.q_des, 150)
            q_low, ep2, er2 = self.ik(p - 0.035 * UP, R, q, 60)
            cost = ep + ep2 + 0.05 * (er + er2)
            if best is None or cost < best[0]:
                best = (cost, quarter, p, R, yaw_goal)
            if cost < 0.006:
                break
        cost, quarter, p, R, yaw_goal = best
        if cost > 0.02:  # cannot align to the lower cube: keep the current yaw
            yaw_goal = self.byaw(self.target)
            p, R = self.cube_correction(goal, yaw_goal)
        # later corrections keep the chosen quarter turn
        a = R @ self.obs["grasp_site_mat"].T @ self.bmat(self.target)
        up = int(np.argmax(np.abs(a[2])))
        yaw_goal = np.arctan2(a[1, (up + 1) % 3], a[0, (up + 1) % 3])
        mid = 0.5 * (self.p_des + p)
        mid[2] = self.LIFT + 0.01
        yield from self.move_cart(mid, rot_from_vec(0.5 * vec_from_rot(R @ self.R_des.T)) @ self.R_des,
                                  0.3 * self.SPEED, 1.5 * self.SPEED)
        yield from self.move_cart(p, R, 0.25 * self.SPEED, 1.5 * self.SPEED)
        yield from self.hold(0.25)
        for height, speed in ((0.065, 0.1), (0.0505, 0.05)):
            for it in range(2):
                if not self.holding():
                    print("lost cube during transport")
                    return
                d = self.bpos(self.dest)
                goal = d + height * UP
                p_new, R_new = self.cube_correction(goal, yaw_goal)
                # correction relative to current command (compensates tracking error)
                sm, sp = self.obs["grasp_site_mat"], self.obs["grasp_site_pos"]
                dp = p_new - sp
                dR = vec_from_rot(R_new @ sm.T)
                p = self.p_des + np.clip(dp, -0.05, 0.05)
                R = rot_from_vec(dR) @ self.R_des
                yield from self.move_cart(p, R, speed, 0.8, 0.3)
                yield from self.hold(0.15)
        e = self.bpos(self.target) - self.bpos(self.dest)
        print(f"t={self.obs['t']:.2f} placing: cube-dest={e.round(4)}")
        yield from self.ramp_closure(0.0, 0.8)
        yield from self.hold(0.1)
        xh = self.R_des[:, 0].copy()
        xh[2] = 0
        xh /= np.linalg.norm(xh)
        yield from self.move_cart(self.p_des + 0.09 * UP - 0.005 * xh, self.R_des, 0.12)
        yield from self.hold(0.7)
        e = self.bpos(self.target) - self.bpos(self.dest)
        print(f"t={self.obs['t']:.2f} released: cube-dest={e.round(4)} stacked={self.stacked()}")

    def act(self, obs):
        self.obs = obs
        self.record()
        if self.gen is None:
            self.gen = self.run()
        return next(self.gen)
