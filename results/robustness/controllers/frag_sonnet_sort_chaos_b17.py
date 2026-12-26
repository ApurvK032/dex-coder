import numpy as np
import mujoco

DT = 0.04
SHOULDER = np.array([1.0, 0, 0, 0, 0, 0, 0])
TABLE_Z = 0.78
PROBE_YAW = 0.6
DROP_Z = 0.872            # cube centre height at release
PROBE_BIAS = 0.0          # contact compliance correction (m)
GRASP_UP = 0.012          # grasp site height above the cube centre
GRASP_SIDE = -0.007       # sideways shift of the grasp site, healthy hand (no fling on release)
LIMP_UP = 0.012
LIMP_SIDE = 0.017         # shift towards the dead finger so the live one is centred


def rot_top(th):
    """Palm-down hand, fingers pointing along yaw th."""
    x = np.array([np.cos(th), np.sin(th), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


def rot_interp(R0, R1, a):
    q0, q1, dq = np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(q0, R0.flatten())
    mujoco.mju_mat2Quat(q1, R1.flatten())
    mujoco.mju_subQuat(dq, q1, q0)
    q = q0.copy()
    mujoco.mju_quatIntegrate(q, dq, a)
    M = np.zeros(9)
    mujoco.mju_quat2Mat(M, q)
    return M.reshape(3, 3)


class Controller:
    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.qadr = np.array(robot.arm_qpos_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.home = np.array(robot.home_arm, float)
        self.off = np.zeros(7)        # reported minus true joint angle
        act = [self.m.actuator(j).id for j in robot.arm_joints]
        self.kp = self.m.actuator_gainprm[act, 0].copy()
        self.kv = -self.m.actuator_biasprm[act, 2].copy()
        self.hand_geoms = []
        for g in range(self.m.ngeom):
            name = self.m.body(self.m.geom_bodyid[g]).name
            if (("right_hand" in name or "right_wrist" in name) and
                    (self.m.geom_contype[g] or self.m.geom_conaffinity[g])):
                self.hand_geoms.append((g, self._verts(g)))
        self.cmd = self.home.copy()
        self.closure = 0.0
        self.obs = None
        self.gen = None
        self.side = GRASP_SIDE
        self.up = GRASP_UP
        self.rest = np.array([-0.2, -0.6, 0.0, -0.3, -0.9, 0.0, 0.5])

    # ------------------------------------------------------------ kinematics
    def _verts(self, g):
        m = self.m
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            return m.mesh_vert[a:a + n].copy()
        s = m.geom_size[g]
        if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
            s = np.array([s[0], s[0], s[1] + s[0]])
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            s = np.array([s[0]] * 3)
        return np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * s

    def _set(self, q, hand=None):
        self.d.qpos[self.qadr] = q
        if hand is not None:
            self.d.qpos[self.hadr] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q):
        self._set(q)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def lowest(self, q, hand):
        self._set(q, hand)
        z = 10.0
        for g, v in self.hand_geoms:
            z = min(z, (v @ self.d.geom_xmat[g].reshape(3, 3)[2] + self.d.geom_xpos[g][2]).min())
        return z

    def ik(self, pos, R, q0, iters=100, wrot=0.3):
        lo, hi = self.lo - self.off, self.hi - self.off
        q = np.clip(q0, lo, hi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            self._set(q)
            p = self.d.site_xpos[self.sid]
            Rc = self.d.site_xmat[self.sid].reshape(3, 3)
            ep = pos - p
            er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 3e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dadr], wrot * jr[:, self.dadr]])
            e = np.r_[ep, wrot * er]
            A = J.T @ np.linalg.inv(J @ J.T + 2e-4 * np.eye(6))
            # posture bias in the redundant direction keeps joints off their limits
            dq = A @ e + (np.eye(7) - A @ J) @ (0.03 * (self.rest - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        p, Rc = self.fk(q)
        ang = np.arccos(np.clip((np.trace(Rc.T @ R) - 1) / 2, -1, 1))
        return q, float(np.linalg.norm(pos - p)), float(ang)

    def best_ik(self, pos, R, seeds, wrot=0.3):
        best = None
        for s in seeds:
            q, ep, er = self.ik(pos, R, s, 150, wrot)
            c = ep + 0.05 * er
            if best is None or c < best[0]:
                best = (c, q, ep, er)
            if c < 0.003:
                break
        return best

    # ------------------------------------------------------------ motion
    def action(self):
        return np.r_[self.cmd, self.closure]

    def toward(self, q_true, maxstep=0.078):
        goal = np.clip(q_true + self.off, self.lo, self.hi)
        self.cmd = self.cmd + np.clip(goal - self.cmd, -maxstep, maxstep)
        return goal

    def settle(self, limit=25, vel=0.12):
        """Wait until the last command has been executed and the arm is still."""
        calm = 0
        for _ in range(limit):
            yield self.action()
            o = self.obs
            if (np.abs(o["arm_target"] - self.cmd).max() < 0.002 and
                    np.abs(o["qvel"][:7]).max() < vel and abs(o["closure"] - self.closure) < 0.01):
                calm += 1
                if calm >= 2:
                    return
            else:
                calm = 0

    def move_joint(self, q_true, maxstep=0.07):
        for _ in range(100):
            goal = self.toward(q_true, maxstep)
            yield self.action()
            if np.abs(goal - self.cmd).max() < 1e-6:
                break

    def move_cart(self, p1, R1, speed=0.25, wrot=0.3, stop=None):
        """Straight-line move of the grasp site from the commanded pose."""
        q = self.cmd - self.off
        p0, R0 = self.fk(q)
        ang = np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1))
        n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / (speed * DT), ang / 0.05))))
        for i in range(n):
            a = (i + 1) / n
            q, _, _ = self.ik(p0 + (p1 - p0) * a, rot_interp(R0, R1, a), q, 30, wrot)
            self.toward(q)
            yield self.action()
            if stop is not None and stop():
                return
        for _ in range(20):
            goal = self.toward(q)
            if np.abs(goal - self.cmd).max() < 1e-6:
                break
            yield self.action()

    # ------------------------------------------------------------ sensing
    def cube(self, color=None):
        return np.array(self.obs["blocks"][color or self.task["target"]]["pos"], float)

    def site_true(self):
        return self.fk(self.obs["qpos"][:7] - self.off)

    def force(self):
        """External force on the hand, estimated from the servo effort."""
        o = self.obs
        tau = self.kp * (o["arm_target"] - o["qpos"][:7]) - self.kv * o["qvel"][:7]
        self._set(o["qpos"][:7] - self.off)
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, None, self.sid)
        J = jp[:, self.dadr]
        return -np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), J @ tau)

    # ------------------------------------------------------------ calibration
    def probe_spot(self):
        cubes = [self.cube(c) for c in ("red", "green", "blue")]
        cands = [(0.25, 0.02), (0.25, -0.03), (0.28, -0.2), (0.3, -0.15), (0.24, 0.0),
                 (0.22, 0.04)]
        u = np.array([np.cos(PROBE_YAW), np.sin(PROBE_YAW)])
        for x, y in cands:
            thumb = np.array([x, y]) - 0.045 * u
            if min(np.linalg.norm(thumb - c[:2]) for c in cubes) > 0.11:
                return np.array([x, y])
        return max((np.array(c) for c in cands),
                   key=lambda p: min(np.linalg.norm(p - 0.045 * u - c[:2]) for c in cubes))

    def calibrate(self):
        """Check the fingers, then touch the table to measure the shoulder sensor."""
        xy = self.probe_spot()
        R = rot_top(PROBE_YAW)
        hand_open = np.zeros(7)
        hand_open[1] = 0.25
        # site height at which the lowest hand point touches the table
        q_ref, _, _ = self.ik(np.r_[xy, 0.83], R, self.home, 200)
        zc = 0.83 - (self.lowest(q_ref, hand_open) - TABLE_Z)
        self.closure = 0.4
        # joint move to a hub pose: this path stays above the table
        hub, _, _ = self.ik(np.array([0.25, -0.12, 1.0]), rot_top(0.4), self.rest, 200)
        yield from self.move_joint(hub)
        yield from self.move_cart(np.r_[xy, 0.95], R, 0.3)
        yield from self.settle()
        h = self.obs["qpos"][7:]
        limp_index = h[3] < 0.6 and h[4] < 0.2
        limp_middle = h[5] < 0.6 and h[6] < 0.2
        if limp_index != limp_middle:
            self.side = LIMP_SIDE if limp_index else -LIMP_SIDE
            self.up = LIMP_UP
            print("probe: limp %s finger" % ("index" if limp_index else "middle"))
        self.closure = 0.0
        yield from self.move_cart(np.r_[xy, zc + 0.06], R, 0.2)
        yield from self.settle(20)
        base = []
        hits = [0]
        hit_q = [None]
        found = [None]
        es = np.linspace(-0.2, 0.2, 201)
        start_target = self.obs["arm_target"].copy()

        def stop():
            if np.abs(self.obs["arm_target"] - start_target).max() < 0.004:
                return False
            fz = self.force()[2]
            if len(base) < 10:
                base.append(fz)
                return False
            b = np.array(base[3:])
            med = np.median(b)
            noise = 1.5 * np.median(np.abs(b - med))
            thr = max(6.0, 4.0 * noise)
            if fz - med > thr:
                hits[0] += 1
                if hits[0] == 1:
                    hit_q[0] = (self.obs["qpos"][:7].copy(), self.obs["qpos"][7:].copy())
            else:
                hits[0] = 0
            if hits[0] < (2 if noise < 1.5 else 3):
                return False
            q_rep, hand = hit_q[0]
            err = [abs(self.lowest(q_rep - e * SHOULDER, hand) - (TABLE_Z - PROBE_BIAS)) for e in es]
            e = float(es[int(np.argmin(err))])
            if abs(e) > np.radians(10.5):      # false alarm: far from the table
                hits[0] = 0
                return False
            found[0] = e
            return True

        yield from self.move_cart(np.r_[xy, zc - 0.065], R, 0.04, stop=stop)
        if found[0] is None:     # still descending in the delay pipeline
            for _ in range(15):
                yield self.action()
                if stop():
                    break
        e = found[0]
        if e is not None:
            print("probe: shoulder offset estimate %.1f deg" % np.degrees(e))
            if abs(e) > 0.06:
                if abs(abs(e) - np.radians(8)) < 0.035:
                    e = np.sign(e) * np.radians(8)
                self.off = e * SHOULDER
        else:
            print("probe: no contact")
        cur = self.fk(self.cmd - self.off)[0]
        yield from self.move_cart(np.r_[cur[:2], max(cur[2], TABLE_Z) + 0.16], R, 0.25)

    # ------------------------------------------------------------ grasp
    def plan_grasp(self, shift, extra):
        obs = self.obs
        color = self.task["target"]
        cp = self.cube() + shift
        yaw = obs["blocks"][color]["yaw"]
        th0 = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        others = [self.cube(c) for c in obs["blocks"] if c != color]
        best = None
        for k in (0, 1, -1, 2):
            th = th0 + k * np.pi / 2
            R = rot_top(th)
            pg = cp + R @ np.array([0.0, -self.up, self.side + extra])
            pre = pg + [0, 0, 0.09]
            a = self.best_ik(pre, R, [self.cmd - self.off, self.home, self.rest])
            b = self.best_ik(pg, R, [a[1], self.home])
            cost = 10 * (a[0] + b[0]) + 0.02 * abs(th)
            for o in others:
                rel = R.T @ (o - cp)
                x, z = rel[0], rel[2] - self.side
                thumb = max(0.0, 0.05 - max(abs(x + 0.055), abs(z) * 0.9))
                fing = max(0.0, 0.065 - max(abs(x - 0.055) * 1.2, abs(z)))
                cost += 6 * thumb + 3 * fing
            if best is None or cost < best[0]:
                best = (cost, R, pg, pre)
        return best[1], best[2], best[3]

    def grasp(self, shift, extra=0.0):
        R, pg, pre = self.plan_grasp(shift, extra)
        self.closure = 0.0
        cur = self.fk(self.cmd - self.off)[0]
        zsafe = max(0.94, pre[2])
        if cur[2] < zsafe - 0.01:
            yield from self.move_cart(np.r_[cur[:2], zsafe], R, 0.3, wrot=0.15)
        yield from self.move_cart(np.r_[pre[:2], zsafe], R, 0.3)
        yield from self.move_cart(pre, R, 0.2)
        yield from self.settle(15)
        yield from self.move_cart(pg, R, 0.12)
        yield from self.settle(20)
        for i in range(8):
            self.closure = (i + 1) / 8
            yield self.action()
        yield from self.settle(20)
        for _ in range(4):
            yield self.action()
        z0 = self.cube()[2]
        p = self.fk(self.cmd - self.off)[0]
        yield from self.move_cart(p + [0, 0, 0.12], R, 0.2)
        yield from self.settle(12)
        ok = self.cube()[2] > z0 + 0.05 and self.holding()
        print("grasp t=%.1f lifted=%s cube=%s" % (self.obs["t"], ok, np.round(self.cube(), 3)))
        return ok

    def holding(self):
        p = self.site_true()[0]
        return np.linalg.norm(self.cube() - p) < 0.09

    # ------------------------------------------------------------ place
    def place(self):
        bxy = np.array(self.robot.bin_xy[self.task["destination"]], float)
        p, R = self.site_true()
        rel = self.cube() - p
        yawc = np.arctan2(R[1, 0], R[0, 0])
        # choose a hand yaw that reaches the bin comfortably
        best = None
        for th in (yawc, 0.0, 0.4, -0.4, 0.8, -0.8):
            Rb = rot_top(th)
            rel_b = Rb @ (R.T @ rel)
            goal = np.r_[bxy, DROP_Z] - rel_b
            r = self.best_ik(goal, Rb, [self.cmd - self.off, self.home], wrot=0.15)
            cost = r[2] + 0.02 * r[3] + 0.002 * abs(th - yawc)
            if best is None or cost < best[0]:
                best = (cost, Rb, rel_b)
        _, Rb, rel_b = best
        cz = self.cube()[2]
        if cz < 0.93:
            yield from self.move_cart(p + [0, 0, 0.94 - cz], R, 0.2, wrot=0.15)
        if not self.holding():
            return False
        goal = np.r_[bxy, 0.94] - rel_b
        yield from self.move_cart(goal, Rb, 0.25, wrot=0.15)
        yield from self.settle(12)
        if not self.holding():
            return False
        goal = self.fk(self.cmd - self.off)[0] + (np.r_[bxy, DROP_Z] - self.cube())
        yield from self.move_cart(goal, Rb, 0.12, wrot=0.15)
        lift = 0.0
        for _ in range(3):
            yield from self.settle(15)
            if not self.holding():
                return False
            cmd_p = self.fk(self.cmd - self.off)[0]
            blocked = np.linalg.norm(self.site_true()[0] - cmd_p) > 0.025
            if blocked:       # snagged on a wall: come back up and re-centre
                lift += 0.025
                goal = np.r_[self.site_true()[0][:2], cmd_p[2] + 0.05]
                yield from self.move_cart(goal, Rb, 0.1, wrot=0.15)
                yield from self.settle(15)
                cmd_p = self.fk(self.cmd - self.off)[0]
            err = np.r_[bxy, DROP_Z + lift] - self.cube()
            if not blocked and np.linalg.norm(err[:2]) < 0.012 and abs(err[2]) < 0.015:
                break
            yield from self.move_cart(cmd_p + np.clip(err, -0.06, 0.06), Rb, 0.1, wrot=0.15)
        print("release t=%.1f cube=%s" % (self.obs["t"], np.round(self.cube(), 3)))
        # open in one jump: a slow opening lets the fingers roll the cube out
        self.closure = 0.3
        yield from self.settle(15)
        self.closure = 0.0
        yield from self.settle(15)
        p = self.fk(self.cmd - self.off)[0]
        yield from self.move_cart(p + [0, 0, 0.09], Rb, 0.15, wrot=0.15)
        for _ in range(15):
            yield self.action()
        return self.in_bin()

    def in_bin(self):
        bxy = np.array(self.robot.bin_xy[self.task["destination"]], float)
        c = self.cube()
        return bool(np.all(np.abs(c[:2] - bxy) < self.robot.bin_inner_half_size) and c[2] < 0.84)

    # ------------------------------------------------------------ main
    def run(self):
        for _ in range(3):
            yield self.action()
        yield from self.calibrate()
        # (world x, world y, extra sideways shift of the site) per retry
        shifts = [(0, 0, 0), (0, 0, 0), (0, 0, 0.012), (0, 0, -0.012), (0.025, 0, 0),
                  (-0.025, 0, 0), (0, 0.025, 0), (0, -0.025, 0), (0.045, 0, 0),
                  (-0.045, 0, 0)]
        i = 0
        while True:
            if self.in_bin():
                break
            if self.cube()[2] < TABLE_Z - 0.03:
                break
            sh = shifts[i % len(shifts)]
            i += 1
            ok = yield from self.grasp(np.array([sh[0], sh[1], 0.0]), sh[2])
            if ok:
                done = yield from self.place()
                print("placed=%s t=%.1f cube=%s" % (done, self.obs["t"], np.round(self.cube(), 3)))
                if not done:
                    i = 0
            else:
                for _ in range(6):
                    self.closure = max(0.0, self.closure - 0.2)
                    yield self.action()
        while True:
            self.closure = 0.0
            yield self.action()

    def act(self, obs):
        self.obs = obs
        if self.gen is None:
            self.cmd = np.array(obs["arm_target"], float)
            self.gen = self.run()
        return next(self.gen)
