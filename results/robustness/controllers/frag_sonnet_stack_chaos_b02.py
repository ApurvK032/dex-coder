import numpy as np
import mujoco

COLORS = ("red", "green", "blue")
HALF = 0.025
CUBE = 0.05


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def hand_rot(th):
    """Palm-down hand: x (fingers) horizontal at yaw th, y down."""
    x = np.array([np.cos(th), np.sin(th), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


def quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def rot_between(a, b):
    """Rotation matrix taking unit vector a to unit vector b."""
    v = np.cross(a, b)
    c = float(a @ b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def rot_vec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def vec_rot(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, v / a, a)
    return quat_mat(q)


def wrap(a, period=2 * np.pi):
    return (a + period / 2) % period - period / 2


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.lo = np.array(robot.arm_lower, float)
        self.hi = np.array(robot.arm_upper, float)
        self.home = np.array(robot.home_arm, float)
        # keep the elbow out: a positive shoulder roll drives the arm into the torso
        self.hi[1] = min(self.hi[1], 0.0)
        self.adr = np.array(robot.arm_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.bias = np.zeros(7)     # reading - actual
        self.q = self.home.copy()   # commanded arm pose (true joint frame)
        self.c = 0.0                # commanded closure
        self.limp = {"index": False, "middle": False}
        self.gen = None
        self.obs = None
        self.log_on = True

    # ------------------------------------------------------------------ basics
    def act(self, obs):
        self.obs = obs
        try:
            if self.gen is None:
                self.gen = self.script()
                return next(self.gen)
            return self.gen.send(obs)
        except StopIteration:
            self.gen = self.idle()
            return next(self.gen)

    def action(self):
        return np.r_[self.q + self.bias, self.c]

    def idle(self):
        while True:
            yield self.action()

    def step(self):
        yield self.action()

    def log(self, *a):
        if self.log_on:
            print(f"t={self.obs['t']:.2f}", *a)

    def block(self, color):
        b = self.obs["blocks"][color]
        return np.array(b["pos"], float), quat_mat(b["quat"])

    def speed(self, color):
        return np.linalg.norm(self.obs["blocks"][color]["linvel"])

    # ------------------------------------------------------------------ kinematics
    def fk(self, q):
        d = self.d
        d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=100):
        q = q0.copy()
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        W = 0.25
        for _ in range(iters):
            pc, Rc = self.fk(q)
            ep = p - pc
            er = 0.5 * sum(np.cross(Rc[:, k], R[:, k]) for k in range(3))
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dadr], W * jr[:, self.dadr]])
            e = np.r_[ep, W * er]
            lam = 2e-5 + 1e-2 * float(e @ e)
            Jp = J.T @ np.linalg.inv(J @ J.T + lam * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.03 * (self.home - q))
            n = np.max(np.abs(dq))
            if n > 0.2:
                dq *= 0.2 / n
            # keep the sent command (with sensor bias) inside the joint limits
            q = np.clip(q + dq, np.maximum(self.lo, self.lo - self.bias),
                        np.minimum(self.hi, self.hi - self.bias))
        pc, Rc = self.fk(q)
        ep = np.linalg.norm(p - pc)
        er = np.linalg.norm(rot_vec(R @ Rc.T))
        return q, ep, er

    def pose_cost(self, p, R):
        q, ep, er = self.ik(p, R, self.home, 200)
        margin = np.min(np.minimum(q - self.lo, self.hi - q))
        return 200 * ep + 5 * er + max(0, 0.15 - margin) * 2, q

    # ------------------------------------------------------------------ motion
    def move(self, p, R, v=0.3, w=2.0, closure=None):
        """Straight Cartesian line of the grasp site from the commanded pose."""
        p0, R0 = self.fk(self.q)
        rv = rot_vec(R @ R0.T)
        dist = np.linalg.norm(p - p0)
        T = max(dist / v * 1.25, np.linalg.norm(rv) / w * 1.25, 0.2)
        n = int(np.ceil(T / 0.04))
        c0 = self.c
        for i in range(1, n + 1):
            s = i / n
            s = 0.4 * s + 0.6 * s * s * (3 - 2 * s)
            q, _, _ = self.ik(p0 + s * (p - p0), vec_rot(s * rv) @ R0, self.q, 30)
            if closure is not None:
                self.c = c0 + (closure - c0) * min(1.0, 2 * i / n)
            yield from self.goto_q(q)

    def goto_q(self, q):
        while True:
            dq = q - self.q
            n = np.max(np.abs(dq))
            if n <= 0.078:
                self.q = q.copy()
                yield self.action()
                return
            self.q = self.q + dq * (0.078 / n)
            yield self.action()

    def settle(self, extra=0, timeout=2.0, vtol=0.04):
        """Wait until the last command has been executed and the arm is still."""
        t0 = self.obs["t"]
        cmd = np.clip(self.q + self.bias, self.lo, self.hi)
        yield self.action()
        while self.obs["t"] - t0 < timeout:
            o = self.obs
            if (np.max(np.abs(np.array(o["arm_target"]) - cmd)) < 2e-3
                    and abs(o["closure"] - self.c) < 2e-3
                    and np.max(np.abs(o["qvel"][:7])) < vtol):
                break
            yield self.action()
        for _ in range(extra):
            yield self.action()

    def ramp_closure(self, c1, T):
        c0 = self.c
        n = max(1, int(round(T / 0.04)))
        for i in range(1, n + 1):
            self.c = c0 + (c1 - c0) * i / n
            yield self.action()

    # ------------------------------------------------------------------ planning
    def grasp_offset(self):
        """Where the cube centre should sit in the grasp-site frame."""
        z = 0.0
        if self.limp["index"] and not self.limp["middle"]:
            z = -0.015
        elif self.limp["middle"] and not self.limp["index"]:
            z = 0.015
        # +y puts the hand a little above the cube centre so the thumb stays off the table
        return np.array([0.006, 0.01, z])

    def clearance(self, color, q, curls=(0.0, 0.5, 0.9, 1.3)):
        """Smallest distance between the open / half-curled hand at arm pose q and the other cubes."""
        m, d = self.m, self.d
        for c in COLORS:
            b = m.body("block_" + c).id
            adr = m.jnt_qposadr[m.body_jntadr[b]]
            d.qpos[adr:adr + 3] = self.obs["blocks"][c]["pos"]
            d.qpos[adr + 3:adr + 7] = self.obs["blocks"][c]["quat"]
        hand = [g for g in range(m.ngeom) if m.geom_contype[g]
                and m.body(m.geom_bodyid[g]).name.startswith(("right_hand", "right_wrist_yaw"))]
        obstacles = [g for g in range(m.ngeom)
                     if m.body(m.geom_bodyid[g]).name in ["block_" + c for c in COLORS if c != color]
                     or m.geom(g).name.startswith("bin_")]
        best = 0.05
        for curl in curls:
            d.qpos[self.adr] = q
            d.qpos[np.array(self.r.hand_qpos_adr)] = [0, 0.25, 0, curl, 0.27 * curl, curl, 0.27 * curl]
            mujoco.mj_kinematics(m, d)
            for g in hand:
                for k in obstacles:
                    if np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[k]) < 0.16:
                        best = min(best, mujoco.mj_geomDistance(m, d, g, k, 0.05, None))
        return best

    def choose_grasp(self, color, avoid=()):
        pos, Rb = self.block(color)
        yaw = np.arctan2(Rb[1, 0], Rb[0, 0])
        best = None
        for k in range(4):
            th = wrap(yaw + k * np.pi / 2)
            if not -1.6 < th < 1.7:
                continue
            R = hand_rot(th)
            site = pos - R @ self.grasp_offset()
            c1, q1 = self.pose_cost(site, R)
            c2, q2 = self.pose_cost(site + [0, 0, 0.1], R)
            cost = c1 + c2
            _, q3 = self.pose_cost(site + [0, 0, 0.03], R)
            clear = min(self.clearance(color, q1), self.clearance(color, q3))
            pre = 0.0
            if clear < 0.008:
                # try coming down with the fingers already partly curled
                curled = min(self.clearance(color, q1, (0.75, 1.0, 1.3)),
                             self.clearance(color, q3, (0.75,)))
                if curled > clear + 0.004:
                    clear, pre = curled, 0.25
                    cost += 0.1
            lift = 0.0
            if clear < 0.004:
                # hold the hand slightly higher, e.g. to get the fingers over a bin wall
                _, qa = self.pose_cost(site + [0, 0, 0.008], R)
                higher = self.clearance(color, qa, (0.75, 1.0, 1.3) if pre else (0.0, 0.5, 0.9, 1.3))
                if higher > clear + 0.004:
                    clear, lift = higher, 0.008
                    cost += 0.2
            cost += 150 * max(0.0, 0.012 - clear)
            pref = np.radians(np.clip(150 * (pos[1] + 0.23), -20, 25))
            cost += 0.15 * abs(wrap(th - pref))
            if any(abs(wrap(th - a)) < 0.2 for a in avoid):
                cost += 0.5
            if best is None or cost < best[0]:
                best = (cost, th, pre, lift)
        self.pre, self.lift = best[2], best[3]
        return best[1]

    # ------------------------------------------------------------------ script
    def calibrate(self):
        o = self.obs
        diff = np.array(o["qpos"][:7], float) - self.home
        self.bias = np.where(np.abs(diff) > 0.05, diff, 0.0)
        if np.any(self.bias):
            self.log("sensor bias (deg)", np.round(np.degrees(self.bias), 2))
        self.q = self.home.copy()

    def check_fingers(self):
        q = self.obs["qpos"][7:]
        c = self.obs["closure"]
        if c < 0.2:
            return
        exp = min(1.0, 2 * c) * 1.5
        idx, mid = q[3], q[5]
        self.limp = {"index": bool(idx < 0.35 * exp), "middle": bool(mid < 0.35 * exp)}
        if any(self.limp.values()):
            self.log("limp fingers", self.limp, "q", np.round(q, 2))

    def done(self):
        a, _ = self.block(self.task["target"])
        b, _ = self.block(self.task["destination"])
        return (np.linalg.norm((a - b)[:2]) < 0.018 and abs(a[2] - b[2] - CUBE) < 0.008)

    def script(self):
        self.calibrate()
        tgt = self.task["target"]
        avoid = []
        # finger test while the hand is still high up
        yield from self.ramp_closure(0.3, 0.16)
        first = True
        for attempt in range(6):
            if first:
                pos, _ = self.block(tgt)
                th = self.choose_grasp(tgt)
                R = hand_rot(th)
                above = pos - R @ self.grasp_offset() + [0, 0, 0.11]
                yield from self.move(above, R, v=0.35)
                yield from self.settle()
                self.check_fingers()
                first = False
            if self.done() and self.c < 0.05:
                yield from self.settle(extra=25)
                if self.done():
                    return
            ok = yield from self.grasp(tgt, avoid)
            if not ok:
                continue
            ok = yield from self.place()
            if ok:
                return

    def grasp(self, tgt, avoid):
        pos, _ = self.block(tgt)
        th = self.choose_grasp(tgt, avoid)
        R = hand_rot(th)
        off = self.grasp_offset()
        p_now, _ = self.fk(self.q)
        self.log("grasp", tgt, np.round(pos, 3), "th", round(float(np.degrees(th))))
        above = pos - R @ off + [0, 0, 0.09]
        if np.linalg.norm((p_now - above)[:2]) > 0.02 and p_now[2] < 0.9:
            yield from self.move(np.array([p_now[0], p_now[1], 0.93]), self.fk(self.q)[1], v=0.25)
        yield from self.move(above, R, v=0.35, closure=0.0)
        yield from self.settle()
        pos, Rb = self.block(tgt)
        # re-align to the measured cube
        yaw = np.arctan2(Rb[1, 0], Rb[0, 0])
        th = th + wrap(yaw - th, np.pi / 2)
        R = hand_rot(th)
        site = pos - R @ off + [0, 0, self.lift]
        pre = self.pre
        yield from self.move(site + [0, 0, 0.045], R, v=0.2, closure=pre)
        yield from self.move(site, R, v=0.12)
        yield from self.settle()
        # while the fingers curl, shift the hand towards them so that the thumb meets
        # the cube and the cube does not have to slide
        for i in range(1, 16):
            self.c = pre + (1 - pre) * i / 15
            s = min(1.0, max(0.0, self.c - pre) / (0.5 - pre))
            q, _, _ = self.ik(site + R[:, 0] * 0.012 * s, R, self.q, 30)
            self.q = q
            yield self.action()
        yield from self.settle(extra=5)
        p_c, R_c = self.fk(self.q)
        yield from self.move(np.array([p_c[0], p_c[1], 0.935]), R, v=0.2)
        yield from self.settle()
        newpos, _ = self.block(tgt)
        if newpos[2] > 0.87:
            rel, _ = self.held()
            if rel[1] < 0.023 or len(avoid) >= 2 or self.obs["t"] > 12:
                return True
            # badly held (by an edge or off to one side): put it back and take it again
            self.log("weak grip, rel", np.round(rel, 3))
            p_c, R_c = self.fk(self.q)
            yield from self.move(p_c - [0, 0, max(0.0, newpos[2] - 0.808)], R, v=0.15)
            yield from self.settle()
        else:
            self.log("grasp failed", np.round(newpos, 3))
        avoid.append(th)
        yield from self.ramp_closure(0.0, 0.4)
        yield from self.settle()
        p_c, R_c = self.fk(self.q)
        yield from self.move(p_c + [0, 0, 0.02], R_c, v=0.2)
        return False

    def held(self):
        """Cube pose relative to the hand (site frame)."""
        pos, Rb = self.block(self.task["target"])
        p, R = self.fk(np.array(self.obs["qpos"][:7]) - self.bias)
        return R.T @ (pos - p), R.T @ Rb

    def place(self):
        tgt, dst = self.task["target"], self.task["destination"]
        rel, Rrel = self.held()
        if np.linalg.norm(rel) > 0.06:
            return False
        dpos, Rd = self.block(dst)
        p, R = self.fk(self.q)
        pos, Rb = self.block(tgt)
        th0 = np.arctan2(R[1, 0], R[0, 0])
        cube_yaw = np.arctan2(Rb[1, 0], Rb[0, 0])
        dyaw = np.arctan2(Rd[1, 0], Rd[0, 0])
        third = [self.block(c)[0] for c in COLORS if c not in (tgt, dst)]

        def level(Rt):
            # tilt the hand so that the held cube ends up flat
            Rc = Rt @ Rrel
            k = int(np.argmax(np.abs(Rc[2, :])))
            up = Rc[:, k] * np.sign(Rc[2, k])
            return rot_between(up, np.array([0, 0, 1.0])) @ Rt

        best = None
        for k in range(-3, 4):
            th = th0 + wrap(dyaw - cube_yaw, np.pi / 2) + k * np.pi / 2
            if not -1.6 < th < 1.7:
                continue
            Rt = level(hand_rot(th))
            site = dpos + [0, 0, CUBE] - Rt @ rel
            c1, _ = self.pose_cost(site, Rt)
            c2, _ = self.pose_cost(site + [0, 0, 0.08], Rt)
            cost = c1 + c2 + 0.15 * abs(wrap(th - th0))
            if best is None or cost < best[0]:
                best = (cost, th, Rt)
        _, th, Rt = best
        self.log("place th", round(float(np.degrees(th))), "rel", np.round(rel, 3))

        hover = dpos + [0, 0, CUBE + 0.035]
        site = hover - Rt @ rel
        zt = max(site[2], 0.935)
        yield from self.move(np.array([site[0], site[1], zt]), Rt, v=0.3, w=1.8)
        yield from self.move(site, Rt, v=0.15)
        yield from self.settle()
        # visual servoing: correct the commanded pose with the measured cube pose
        cmd_p = site.copy()
        for height, tol in ((0.02, 0.006), (0.0005, 0.004)):
            for it in range(4):
                pos, Rb = self.block(tgt)
                if pos[2] < dpos[2] + 0.02 or np.linalg.norm(pos - self.fk(self.q)[0]) > 0.08:
                    self.log("lost cube", np.round(pos, 3))
                    if not self.done():
                        return False
                    break  # it is already where it belongs: just let go
                if height < 0.01 and self.done() and self.speed(tgt) < 0.01:
                    break
                dpos, _ = self.block(dst)
                rel, Rrel = self.held()
                Rt = level(Rt)
                goal = dpos + [0, 0, CUBE + height]
                err = goal - pos
                if it > 0 and np.linalg.norm(err[:2]) < tol and abs(err[2]) < 0.006:
                    break
                cmd_p = cmd_p + err
                yield from self.move(cmd_p, Rt, v=0.1 if height < 0.01 else 0.15)
                yield from self.settle()
                if height < 0.01:
                    pos, _ = self.block(tgt)
                    e = dpos + [0, 0, CUBE] - pos
                    if np.linalg.norm(e[:2]) < 0.008 and e[2] > -0.004:
                        break
        pos, _ = self.block(tgt)
        self.log("release, err", np.round(pos - dpos - [0, 0, CUBE], 4))
        yield from self.ramp_closure(0.5, 0.32)
        yield from self.ramp_closure(0.0, 0.4)
        yield from self.settle(extra=2)
        p, R = self.fk(self.q)
        yield from self.move(p + [0, 0, 0.05], R, v=0.12)
        yield from self.move(p + [0, 0, 0.11], R, v=0.25)
        yield from self.settle(extra=20)
        if self.done():
            return True
        self.log("placement failed", np.round(self.block(tgt)[0], 3), np.round(self.block(dst)[0], 3))
        return False
