import numpy as np
import mujoco

DT = 0.04
TABLE = 0.78
H = 0.025


def rot_down(psi):
    """Palm down, fingers (site x) along heading psi."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


def rot_err(Rc, R):
    return 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))


def rot_interp(R0, R1, s):
    q0, q1 = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q0, R0.flatten())
    mujoco.mju_mat2Quat(q1, R1.flatten())
    if np.dot(q0, q1) < 0:
        q1 = -q1
    q = (1 - s) * q0 + s * q1
    q /= np.linalg.norm(q)
    M = np.zeros(9)
    mujoco.mju_quat2Mat(M, q)
    return M.reshape(3, 3)


class Controller:
    GX = 0.0       # grasp offset along the fingers
    GZ = 0.008     # grasp site height above the cube center
    PRE = 0.1      # closure during the approach
    NCLOSE = 18    # steps used to close
    TH = 0.0       # finger pitch
    MX = 0.0       # hand motion while closing, along fingers
    MZ = 0.0       # hand motion while closing, vertical

    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.lo = robot.arm_lower + 0.01
        self.hi = robot.arm_upper - 0.01
        self.home = np.array(robot.home_arm, float)
        self.e = np.zeros(7)  # true joint = sensed joint + e
        self.qc = None        # commanded arm pose (true joint frame)
        self.closure = 0.0
        self.obs = None
        self.limp = set()
        # hand collision vertices for the table probe
        self.hand_geoms = []
        for g in range(self.m.ngeom):
            b = self.m.body(self.m.geom_bodyid[g]).name
            if ("right_hand" in b or "right_wrist" in b) and self.m.geom_contype[g] and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.m.geom_dataid[g]
                a, n = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
                self.hand_geoms.append((g, self.m.mesh_vert[a:a + n].copy()))
        self.script = self._run()
        self.delayed = False
        self.noisy = None
        self.filt = None
        self.last = None

    # ---------------- kinematics ----------------
    def fk(self, q, hand=None):
        self.d.qpos[self.r.arm_qpos_adr] = q
        if hand is not None:
            self.d.qpos[self.r.hand_qpos_adr] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, pos, R, q0, iters=60, rest=None):
        q = q0.copy()
        rest = self.home if rest is None else rest
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = rot_err(Rc, R)
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.r.arm_dof_adr], 0.25 * jr[:, self.r.arm_dof_adr]])
            err = np.r_[ep, 0.25 * er]
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-5 * np.eye(6))
            dq = Ji @ err + (np.eye(7) - Ji @ J) @ (0.02 * (rest - q))
            n = np.abs(dq).max()
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q

    def ik_error(self, pos, R):
        q = self.ik(pos, R, self.home, iters=150)
        p, Rc = self.fk(q)
        margin = np.min(np.minimum(q - self.lo, self.hi - q))
        return np.linalg.norm(pos - p) + 0.1 * np.linalg.norm(rot_err(Rc, R)), margin

    # ---------------- sensing ----------------
    def q_meas(self):
        return self.obs["qpos"][:7] + self.e

    def site_meas(self):
        return self.fk(self.q_meas(), self.obs["qpos"][7:14])

    def block(self, c):
        return np.array(self.obs["blocks"][c]["pos"], float)

    def yaw(self, c):
        return float(self.obs["blocks"][c]["yaw"])

    # ---------------- motion primitives ----------------
    def action(self):
        return np.r_[self.qc - self.e, self.closure]

    def tick(self):
        yield self.action()

    def wait(self, sec):
        for _ in range(int(round(sec / DT))):
            yield from self.tick()

    def arrived(self, tol):
        tgt = self.obs["arm_target"]
        return (np.abs(tgt - (self.qc - self.e)).max() < 2e-3 and
                np.abs(self.obs["qpos"][:7] - tgt).max() < tol)

    def settle(self, tol=0.01, timeout=1.2):
        if self.delayed:
            timeout += 0.6
        for i in range(int(timeout / DT)):
            yield from self.tick()
            if i >= 1 and self.arrived(tol):
                break

    def move(self, pos, R=None, speed=0.3, rspeed=2.0, closure=None, stop=None):
        """Straight-line move of the grasp site from the commanded pose."""
        p0, R0 = self.fk(self.qc)
        if R is None:
            R = R0
        pos = np.asarray(pos, float)
        ang = np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1))
        n = max(1, int(np.ceil(max(np.linalg.norm(pos - p0) / speed, ang / rspeed) / DT)))
        c0 = self.closure
        # redundancy resolution: drift towards a configuration solved from home
        qg = self.ik(pos, R, self.home, iters=150)
        rest = qg if np.linalg.norm(self.fk(qg)[0] - pos) < 0.004 else None
        i = 0
        k = 0
        while i < n:
            k += 1
            if k > n + 40:
                break
            s = (i + 1) / n
            q = self.ik(p0 + s * (pos - p0), rot_interp(R0, R, s), self.qc, iters=25, rest=rest)
            dq = q - self.qc
            mx = np.abs(dq).max()
            if mx > 0.079:
                self.qc = self.qc + dq * 0.079 / mx
            else:
                self.qc = q
                i += 1
            if closure is not None:
                self.closure = c0 + (closure - c0) * min(1.0, s)
            yield from self.tick()
            if stop is not None and stop():
                return True
        return False

    def joint_move(self, qgoal, speed=1.6, closure=None):
        q0 = self.qc.copy()
        n = max(1, int(np.ceil(np.abs(qgoal - q0).max() / (speed * DT))))
        c0 = self.closure
        for i in range(n):
            s = (i + 1) / n
            self.qc = q0 + s * (qgoal - q0)
            if closure is not None:
                self.closure = c0 + (closure - c0) * s
            yield from self.tick()

    # ---------------- planning helpers ----------------
    def others(self, color):
        return [self.block(c) for c in ("red", "green", "blue") if c != color]

    def choose_place_yaw(self, dest_pos, psi_now, off):
        """Heading to set the cube down with: reachable first, then little rotation."""
        best = None
        cands = [psi_now] + [np.radians(a) for a in (-30, -15, 0, 15, 30, 45, 60, 75)]
        for psi in cands:
            R = rot_down(psi)
            goal = dest_pos + [0, 0, 2 * H] - R @ off
            pen = 0.06 * abs(psi - psi_now)
            for dz in (-0.003, 0.05):
                err, margin = self.ik_error(goal + [0, 0, dz], R)
                pen += 100 * err + 0.3 * max(0, 0.12 - margin)
            if best is None or pen < best[0]:
                best = (pen, psi)
        return best[1]

    def clutter(self, color, pos, psi):
        """Penalty for other cubes or bin walls where the thumb and fingers sweep."""
        x = np.array([np.cos(psi), np.sin(psi)])
        z = np.array([-np.sin(psi), np.cos(psi)])
        # (along fingers, sideways): finger sweep and thumb
        pts = [(u, v) for u in (0.04, 0.055, 0.068, 0.078) for v in (-0.03, 0.0, 0.03)]
        pts += [(-0.048, 0.0), (-0.055, 0.0), (-0.045, 0.012), (-0.045, -0.012)]
        obstacles = [(self.block(c)[:2], self.yaw(c)) for c in ("red", "green", "blue")
                     if c != color and self.block(c)[2] < TABLE + 0.2]
        pen = 0.0
        for u, v in pts:
            p = pos[:2] + u * x + v * z
            for o, yaw in obstacles:
                d = p - o
                cy, sy = np.cos(yaw), np.sin(yaw)
                local = np.array([cy * d[0] + sy * d[1], -sy * d[0] + cy * d[1]])
                dist = np.linalg.norm(np.maximum(np.abs(local) - H, 0))
                if dist < 0.018:
                    pen += 25 * (0.018 - dist) + 0.1
            for center in self.r.bin_xy.values():
                out = np.max(np.abs(p - np.array(center)))
                lim = self.r.bin_inner_half_size + self.r.bin_wall_thickness + 0.012
                if out < lim:
                    pen += 25 * min(0.018, lim - out) + 0.1
        return pen

    def choose_yaw(self, color, pos):
        base = self.yaw(color)
        pref = np.radians(np.interp(pos[1], [-0.33, -0.11], [-20, 30]))
        cands = []
        for k in range(-4, 5):
            for delta in np.radians([0, -12, 12, -22, 22]):
                psi = base + k * np.pi / 2 + delta
                if -1.3 < psi < 1.7:
                    cheap = 0.3 * abs(psi - pref) + 1.6 * abs(delta) + self.clutter(color, pos, psi)
                    cands.append((cheap, psi))
        best = None
        for pen, psi in sorted(cands):
            if best is not None and pen >= best[0]:
                break
            err, margin = self.ik_error(np.r_[pos[:2], TABLE + 0.035], rot_down(psi))
            pen += 100 * err + max(0, 0.15 - margin)
            err1, m1 = self.ik_error(np.r_[pos[:2], TABLE + 0.12], rot_down(psi))
            pen += 60 * err1 + 0.5 * max(0, 0.15 - m1)
            if best is None or pen < best[0]:
                best = (pen, psi)
        return best[1]

    # ---------------- calibration by touching the table ----------------
    def lowest_z(self, q, hand):
        self.fk(q, hand)
        z = 10.0
        for g, V in self.hand_geoms:
            Rg = self.d.geom_xmat[g].reshape(3, 3)
            z = min(z, (V @ Rg[2]).min() + self.d.geom_xpos[g][2])
        return z

    def probe_spot(self):
        blocks = [self.block(c) for c in ("red", "green", "blue")]
        tgt = self.block(self.task["target"])
        best = None
        # the thumb tip lands ~6 cm behind the site: stay well inside the table edge (x = 0.14)
        for x in (0.27, 0.29, 0.31):
            # y above -0.07 the arm does not track well enough for a clean touch
            for y in np.arange(-0.37, -0.075, 0.03):
                pos = np.array([x, y])
                psi = np.radians(np.interp(y, [-0.33, -0.11], [-15, 30]))
                u = np.array([np.cos(psi), np.sin(psi)])
                clear = min(np.linalg.norm(b[:2] - (pos + off * u))
                            for b in blocks for off in (-0.08, -0.045, -0.01))
                err, margin = self.ik_error(np.r_[pos, 0.81], rot_down(psi))
                # the touch may have to go well below the nominal height
                err2, m2 = self.ik_error(np.r_[pos, 0.75], rot_down(psi))
                if max(err, err2) > 0.004:
                    continue
                margin = min(margin, m2)
                score = min(clear, 0.085) * 20 - np.linalg.norm(pos - tgt[:2]) - 0.3 * max(0, 0.2 - margin)
                if best is None or score > best[0]:
                    best = (score, pos, psi, clear)
        return best[1], best[2]

    def probe(self):
        pos, psi = self.probe_spot()
        R = rot_down(psi)
        yield from self.move(np.r_[pos, 0.905], R, speed=0.45, rspeed=2.5, closure=0.0)
        yield from self.move(np.r_[pos, 0.87], R, speed=0.25)
        yield from self.settle(0.008, 0.8)
        hist = []

        def touched():
            tgt = self.obs["arm_target"]
            hist.append(tgt.copy())
            v = (hist[-1] - hist[-2]) if len(hist) > 1 else np.zeros(7)
            meas = self.obs["qpos"][:7]
            pm, _ = self.fk(meas + self.e)
            # expected servo lag: about one control step behind a moving target
            pt, _ = self.fk(tgt - v * 1.0 + self.e)
            # ignore the first steps: the arm may still be catching up
            return len(hist) > 6 and pm[2] - pt[2] > 0.0035

        hit = yield from self.move(np.r_[pos, 0.745], R, speed=0.07, stop=touched)
        if not hit:
            for _ in range(15):
                yield from self.tick()
                if touched():
                    hit = True
                    break
        if hit:
            q = self.obs["qpos"][:7].copy()
            hand = self.obs["qpos"][7:14].copy()
            a, b = -0.3, 0.3
            d0 = np.zeros(7)

            def f(x):
                d0[0] = x
                return self.lowest_z(q + d0, hand) - TABLE

            xs = np.linspace(a, b, 121)
            vals = np.array([f(x) for x in xs])
            roots = [xs[i] - vals[i] * (xs[i + 1] - xs[i]) / (vals[i + 1] - vals[i])
                     for i in range(len(xs) - 1) if vals[i] * vals[i + 1] <= 0 and vals[i] != vals[i + 1]]
            if roots:
                est = min(roots, key=abs)
                print("probe: touched, shoulder offset estimate %.4f rad" % est)
                if abs(est) < 0.05:
                    new = 0.0
                elif abs(abs(est) - np.radians(8)) < 0.04:
                    new = np.sign(est) * np.radians(8)
                else:
                    new = est
                de = np.zeros(7)
                de[0] = new - self.e[0]
                self.e = self.e + de
                # keep the physical command unchanged
                self.qc = np.clip(self.qc + de, self.lo, self.hi)
        else:
            print("probe: no contact")
        p, R2 = self.fk(self.qc)
        yield from self.move(np.r_[p[:2], 0.89], R2, speed=0.3)

    # ---------------- main behaviour ----------------
    def pick(self, color, attempt):
        pos = self.block(color)
        psi = self.choose_yaw(color, pos)
        R = rot_down(psi)
        x, z = R[:, 0].copy(), R[:, 2].copy()
        # pitch the fingers slightly (positive: fingertips down)
        c, s = np.cos(self.TH), np.sin(self.TH)
        R = R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        shift = np.zeros(3)
        if "index" in self.limp:
            shift += 0.012 * z
        if "middle" in self.limp:
            shift -= 0.012 * z
        jitter = [(0, 0, 0), (0, 0, -0.008), (0.012, 0, 0), (-0.012, 0, 0), (0, 0.012, 0), (0, -0.012, 0)][attempt % 6]
        shift = shift + jitter[0] * x + jitter[1] * z + np.array([0, 0, jitter[2]])
        shift = shift + self.GX * x + np.array([0, 0, self.GZ])
        grasp = pos + shift
        above = grasp + [0, 0, 0.085]
        yield from self.move(above, R, speed=0.45, rspeed=2.5, closure=self.PRE)
        yield from self.settle(0.012, 0.8)
        pos = self.block(color)
        grasp = pos + shift
        yield from self.move(grasp + [0, 0, 0.04], R, speed=0.2)
        yield from self.move(grasp, R, speed=0.1)
        yield from self.settle(0.008, 0.8)
        # close
        n = self.NCLOSE
        c0 = self.closure
        for i in range(n):
            self.closure = c0 + (1.0 - c0) * (i + 1) / n
            if self.MX or self.MZ:
                q = self.ik(grasp + (i + 1) / n * (self.MX * x + np.array([0, 0, self.MZ])), R,
                            self.qc, iters=20)
                self.qc = q
            yield from self.tick()
        yield from self.settle(0.05, 0.8)
        yield from self.wait(0.2)
        self.check_fingers()
        yield from self.move(grasp + [0, 0, 0.09], R, speed=0.2)
        yield from self.settle(0.015, 0.8)
        # a cube that slid in the grip places badly: put it back and take it again
        if self.holding(color) and self.obs["t"] < 14 and self.bad_grip(color):
            print("t=%.1f poor grip, regrasping" % self.obs["t"])
            yield from self.move(grasp + [0, 0, 0.004], R, speed=0.15)
            yield from self.settle(0.01, 0.5)
            for i in range(10):
                self.closure = 1.0 - 0.9 * (i + 1) / 10
                yield from self.tick()
            yield from self.wait(0.12)
            yield from self.move(grasp + [0, 0, 0.09], R, speed=0.2)
            return False
        return True

    def bad_grip(self, color):
        p, Rm = self.site_meas()
        off = Rm.T @ (self.block(color) - p)
        M = np.zeros(9)
        mujoco.mju_quat2Mat(M, np.array(self.obs["blocks"][color]["quat"], float))
        up = np.abs(M.reshape(3, 3)[2]).max()
        return abs(off[0] + 0.01) > 0.022 or off[1] > 0.022 or up < np.cos(0.3)

    def check_fingers(self):
        h = self.obs["qpos"][7:14]
        # a healthy finger that is commanded shut is either curled or pushed against the cube
        if h[3] < 0.15 and abs(h[4]) < 0.1:
            self.limp.add("index")
        if h[5] < 0.15 and abs(h[6]) < 0.1:
            self.limp.add("middle")

    def holding(self, color):
        b = self.block(color)
        p, _ = self.site_meas()
        return b[2] > TABLE + 0.055 and np.linalg.norm(b - p) < 0.11

    def place(self, color, dest):
        def goal_cube():
            d = self.block(dest)
            return d + [0, 0, 2 * H]

        p, Rm = self.site_meas()
        off = Rm.T @ (self.block(color) - p)
        _, R = self.fk(self.qc)
        psi_now = np.arctan2(R[1, 0], R[0, 0])
        R = rot_down(self.choose_place_yaw(self.block(dest), psi_now, off))
        # tilt the hand so that the held cube ends up level
        M = np.zeros(9)
        mujoco.mju_quat2Mat(M, np.array(self.obs["blocks"][color]["quat"], float))
        C = M.reshape(3, 3)
        up = C[:, np.argmax(np.abs(C[2]))]
        up = up * np.sign(up[2])
        axis = np.cross(up, [0.0, 0.0, 1.0])
        s = np.linalg.norm(axis)
        tilt = np.arctan2(s, up[2])
        if 0.04 < tilt < 0.6:
            quat, T = np.zeros(4), np.zeros(9)
            mujoco.mju_axisAngle2Quat(quat, axis / s, tilt)
            mujoco.mju_quat2Mat(T, quat)
            R = T.reshape(3, 3) @ R

        def target_site(dz):
            # command shift that brings the held cube to the goal with heading R
            pc, _ = self.fk(self.qc)
            p, Rm = self.site_meas()
            off = Rm.T @ (self.block(color) - p)
            return pc + (goal_cube() + [0, 0, dz] - self.block(color)) - (R - Rm) @ off

        # across (the lift has already cleared the other cubes), then down
        yield from self.move(target_site(0.045), R, speed=0.35)
        yield from self.settle(0.012, 1.0)
        if not self.holding(color):
            return False
        yield from self.move(target_site(0.035), R, speed=0.15)
        yield from self.settle(0.006, 0.8)
        yield from self.move(target_site(0.012), R, speed=0.1)
        yield from self.settle(0.005, 0.6)
        if not self.holding(color):
            return False
        z0 = self.block(dest)[2]

        def resting():
            zd = self.block(dest)[2]
            gap = self.block(color)[2] - zd - 2 * H
            return gap < 0.001 or (zd < z0 - 0.0007 and gap < 0.004)

        if self.delayed or self.noisy:
            # feedback would act too late or on noise: go to the exact height, do not press
            yield from self.move(target_site(0.0005), R, speed=0.025)
            yield from self.settle(0.004, 0.6)
        elif not resting():
            yield from self.move(target_site(-0.003), R, speed=0.025, stop=resting)
        yield from self.wait(0.2)
        # open: thumb first, then the fingers while the hand starts to rise
        c0 = self.closure
        n = 8
        for i in range(n):
            self.closure = c0 + (0.4 - c0) * (i + 1) / n
            yield from self.tick()
        yield from self.wait(0.12)
        pc, R = self.fk(self.qc)
        yield from self.move(pc + [0, 0, 0.025], R, speed=0.08, closure=0.0)
        pc, R = self.fk(self.qc)
        yield from self.move(pc + [0, 0, 0.065], R, speed=0.2)
        return True

    def on_top(self):
        a = self.block(self.task["target"])
        b = self.block(self.task["destination"])
        return np.linalg.norm(a[:2] - b[:2]) < 0.02 and abs(a[2] - b[2] - 2 * H) < 0.01

    def _run(self):
        self.qc = self.obs["arm_target"] + self.e
        color, dest = self.task["target"], self.task["destination"]
        yield from self.probe()
        attempt = 0
        while True:
            if not self.on_top():
                good = yield from self.pick(color, attempt)
                if not good or not self.holding(color):
                    print("t=%.1f pick failed, attempt %d, block" % (self.obs["t"], attempt), self.block(color).round(3))
                    attempt += 1
                    self.closure = 0.0
                    pc, R = self.fk(self.qc)
                    yield from self.move(pc + [0, 0, 0.05], R, speed=0.2, closure=0.0)
                    continue
                print("t=%.1f picked; cube-site" % self.obs["t"], (self.block(color) - self.site_meas()[0]).round(3))
                ok = yield from self.place(color, dest)
                if not ok:
                    print("t=%.1f lost cube during place" % self.obs["t"])
                    self.closure = 0.0
                    attempt += 1
                    continue
                print("t=%.1f placed, on_top=%s" % (self.obs["t"], self.on_top()))
                yield from self.wait(0.8)
            else:
                # keep clear and hand open
                self.closure = 0.0
                p, _ = self.fk(self.qc)
                if p[2] < TABLE + 0.17:
                    yield from self.move(p + [0, 0, 0.05], None, speed=0.1)
                yield from self.wait(0.4)

    def sense(self, obs):
        """Notice late commands and noisy cube poses; smooth the latter."""
        if self.last is not None and np.abs(obs["arm_target"] - self.last[:7]).max() > 0.012:
            # tested with late commands: the normal timing works better than
            # longer settles, so this stays off
            self.delayed = False
        pos = {c: np.array(b["pos"], float) for c, b in obs["blocks"].items()}
        if self.filt is None:
            self.filt = pos
            return
        if self.noisy is None:  # second frame: the cubes are still at rest
            self.noisy = max(np.abs(pos[c] - self.filt[c]).max() for c in pos) > 3e-4
        for c in pos:
            if self.noisy and np.linalg.norm(pos[c] - self.filt[c]) < 0.01:
                self.filt[c] = self.filt[c] + 0.3 * (pos[c] - self.filt[c])
            else:
                self.filt[c] = pos[c]
            if self.noisy:
                obs["blocks"][c]["pos"] = self.filt[c].copy()

    def act(self, obs):
        self.obs = obs
        self.sense(obs)
        self.last = np.array(next(self.script), float)
        return self.last.copy()
