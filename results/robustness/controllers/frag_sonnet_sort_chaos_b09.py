import numpy as np
import mujoco

DEBUG = True
FINGER_CLOSED = np.array([1.5, 0.4])
LIFT_Z = 0.945
SHIFT8 = float(np.radians(8))


def log(*a):
    if DEBUG:
        print(*a)


def quat_from_mat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def mat_from_quat(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def grasp_R(psi):
    """Palm down, fingers pointing along heading psi."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Controller:
    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = self.m.qpos0
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, robot.grasp_site)
        self.adr = np.array(robot.arm_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.lo = robot.arm_lower + 0.02
        self.hi = robot.arm_upper - 0.02
        self.table = robot.table_height
        self.jp = np.zeros((3, self.m.nv))
        self.jr = np.zeros((3, self.m.nv))
        hand_geoms = []
        for g in range(self.m.ngeom):
            name = self.m.body(self.m.geom_bodyid[g]).name
            if not (name.startswith("right_") and ("hand" in name or "wrist_yaw" in name)):
                continue
            if not (self.m.geom_contype[g] or self.m.geom_conaffinity[g]):
                continue
            if self.m.geom_type[g] == 7:
                mid = self.m.geom_dataid[g]
                a, n = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
                hand_geoms.append((g, self.m.mesh_vert[a:a + n].copy()))
            else:
                s = self.m.geom_size[g]
                v = np.array([[i * s[0], j * s[1], k * s[2]] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
                hand_geoms.append((g, v))
        self.hand_geoms = hand_geoms

        self.bias = np.zeros(7)      # true angle = reading + bias
        self.delay = 0
        self.delay_known = False
        self.k = 0
        self.closure = 0.0
        self.limp = None             # "index" or "middle"
        self.cloud = None
        self.q_nom = np.array([0.0, -0.3, 0.0, 0.5, 0.0, 0.0, 0.0])
        q, _ = self.ik(np.array([0.24, -0.25, 0.9]), grasp_R(-0.25), self.q_nom, 300)
        self.q_nom = q
        self.q_des = None            # commanded arm pose, true coordinates
        self.pose = None             # commanded grasp pose (pos, quat)
        self.gen = None
        self.home_target = None

    # ---------------- kinematics ----------------
    def fk(self, q_true, hand=None):
        self.d.qpos[self.adr] = q_true
        if hand is not None:
            self.d.qpos[self.hadr] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, pos, R, q0, iters=40):
        q = q0.copy()
        err = 1.0
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
            err = np.linalg.norm(ep) + 0.1 * np.linalg.norm(er)
            if np.linalg.norm(ep) < 4e-4 and np.linalg.norm(er) < 4e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
            J = np.vstack([self.jp[:, self.dadr], 0.3 * self.jr[:, self.dadr]])
            e = np.concatenate([ep, 0.3 * er])
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.03 * (self.q_nom - q))
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q, err

    def lowest_z(self, q_true, hand):
        self.fk(q_true, hand)
        mujoco.mj_forward(self.m, self.d)
        return min(float((v @ self.d.geom_xmat[g].reshape(3, 3)[2] + self.d.geom_xpos[g][2]).min())
                   for g, v in self.hand_geoms)

    # ---------------- state ----------------
    def q_true(self):
        return self.obs["qpos"][:7] + self.bias

    def site(self):
        return self.fk(self.q_true(), self.obs["qpos"][7:])

    def cube(self, name=None):
        return np.array(self.obs["blocks"][name or self.task["target"]]["pos"], float)

    # ---------------- primitives (generators) ----------------
    def emit(self):
        return np.append(self.q_des - self.bias, self.closure)

    def move(self, pos, R, closure=None, speed=0.30, rot_speed=2.0, tol=0.012, settle=True):
        """Straight-line move of the grasp site."""
        p0, q0 = self.pose
        q1 = quat_from_mat(R)
        if np.dot(q0, q1) < 0:
            q1 = -q1
        ang = 2 * np.arccos(np.clip(np.dot(q0, q1), -1, 1))
        dist = np.linalg.norm(pos - p0)
        n = int(np.ceil(max(dist / (speed * 0.04), ang / (rot_speed * 0.04), 1)))
        c0 = self.closure
        i = 0
        guard = 0
        while i < n and guard < 4 * n + 20:
            guard += 1
            s = (i + 1) / n
            s_s = s * s * (3 - 2 * s) * 0.5 + s * 0.5
            p = p0 + s_s * (pos - p0)
            qq = q0 + s_s * (q1 - q0)
            qq /= np.linalg.norm(qq)
            q, _ = self.ik(p, mat_from_quat(qq), self.q_des)
            step = q - self.q_des
            m = np.abs(step).max()
            if m > 0.075:
                self.q_des = self.q_des + step * 0.075 / m
            else:
                self.q_des = q
                self.pose = (p, qq)
                i += 1
            if closure is not None:
                self.closure = c0 + s * (closure - c0)
            yield self.emit()
        if settle:
            yield from self.settle(tol)

    def settle(self, tol=0.012, max_extra=20):
        for i in range(self.delay + max_extra):
            err = np.abs(self.q_true() - self.q_des).max()
            vel = np.abs(self.obs["qvel"][:7]).max()
            if i >= self.delay + 1 and err < tol and vel < 0.15:
                return
            yield self.emit()

    def hold(self, n):
        for _ in range(n):
            yield self.emit()

    def ramp_closure(self, target, rate):
        while abs(self.closure - target) > 1e-6:
            self.closure += float(np.clip(target - self.closure, -rate, rate))
            yield self.emit()

    # ---------------- fault checks ----------------
    def check_fingers(self):
        h = self.obs["qpos"][7:]
        c = float(self.obs["closure"])
        exp = min(1.0, c / 0.5) * FINGER_CLOSED
        ei = np.abs(h[3:5] - exp).max()
        em = np.abs(h[5:7] - exp).max()
        log("finger check c=%.2f idx" % c, h[3:5].round(2), "mid", h[5:7].round(2))
        if ei > 0.45 and em < 0.3:
            self.limp = "index"
        elif em > 0.45 and ei < 0.3:
            self.limp = "middle"

    # ---------------- probe ----------------
    def probe(self):
        """Touch the table with the open hand to calibrate the shoulder pitch reading."""
        R = grasp_R(-0.8)
        xy = np.array([0.24, -0.40])
        # finger test on the way out
        self.closure = 0.3
        yield from self.move(np.array([0.2, -0.42, 0.96]), R, speed=0.3, settle=False)
        yield from self.hold(max(0, self.delay + 16 - self.k))
        self.check_fingers()
        self.closure = 0.0
        low_off = self.lowest_z(self.q_des, np.array([0, 0.25, 0, 0, 0, 0, 0])) - self.fk(self.q_des)[0][2]
        z_start = self.table + 0.075 - low_off
        z_end = self.table - 0.065 - low_off
        yield from self.move(np.array([xy[0], xy[1], z_start]), R, tol=0.006)
        # measure the noise on the joint readings while standing still
        still = []
        for _ in range(8):
            yield self.emit()
            still.append(self.obs["qpos"][:7] - self.obs["arm_target"])
        noise = float(np.std(np.diff(np.array(still), axis=0)) / np.sqrt(2))
        # joint-space straight line: constant target velocity gives a constant servo lag,
        # so any change in the lag means the hand has touched the table
        q_start = self.q_des.copy()
        q_end, _ = self.ik(np.array([xy[0], xy[1], z_end]), R, q_start, 200)
        n = int(np.ceil((z_start - z_end) / 0.0025))
        open_thumb = np.array([0, 0.25, 0])
        E, H, Q = [], [], []
        b0 = self.delay + 4
        b1 = self.delay + 14
        th_e = max(0.0028, 3.5 * noise)
        th_h = max(0.014, 4.0 * noise)
        need = 2 if noise > 3e-4 else 1
        contact = None
        over = 0
        for i in range(n):
            self.q_des = q_start + (q_end - q_start) * (i + 1) / n
            yield self.emit()
            E.append(self.obs["qpos"][:7] - self.obs["arm_target"])
            H.append(self.obs["qpos"][7:10] - open_thumb)
            Q.append(self.obs["qpos"].copy())
            if len(E) > b1 + 2:
                de = np.abs(np.mean(E[-3:], axis=0) - np.mean(E[b0:b1], axis=0)).max()
                dh = np.abs(np.mean(H[-3:], axis=0) - np.mean(H[b0:b1], axis=0)).max()
                over = over + 1 if (de > th_e or dh > th_h) else 0
                if over >= need:
                    contact = np.mean(Q[-3:], axis=0) if need > 1 else Q[-1]
                    log("contact de=%.4f dh=%.4f n=%d noise=%.4f" % (de, dh, len(E), noise))
                    break
        if contact is not None:
            qm, hm = contact[:7], contact[7:]
            lo, hi = -0.35, 0.35

            def f(b):
                return self.lowest_z(qm + np.eye(7)[0] * b, hm) - self.table

            flo, fhi = f(lo), f(hi)
            if flo * fhi < 0:
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    fm = f(mid)
                    if fm * flo > 0:
                        lo, flo = mid, fm
                    else:
                        hi = mid
                b = 0.5 * (lo + hi)
                log("probe shoulder bias estimate %.4f" % b)
                if abs(b) < 0.05:
                    b = 0.0
                elif abs(abs(b) - SHIFT8) < 0.05:
                    b = np.sign(b) * SHIFT8
                else:
                    b = 0.0
                self.set_bias(b)
            else:
                log("probe: no root", flo, fhi)
        else:
            log("probe: no contact, noise", noise)
            self.set_bias(-SHIFT8)
        # lift away: restart from where the hand actually is
        self.q_des = self.obs["arm_target"] + self.bias
        p, Rc = self.fk(self.q_des)
        self.pose = (p, quat_from_mat(Rc))
        yield from self.move(np.array([p[0], p[1], 0.95]), R, speed=0.3, settle=False)

    def set_bias(self, b):
        """Switch calibration hypothesis without moving the physical target."""
        if abs(b - self.bias[0]) < 1e-9:
            return
        log("shoulder bias set to %.3f" % b)
        self.q_des = self.q_des - self.bias
        self.bias[0] = b
        self.q_des = self.q_des + self.bias
        p, Rc = self.fk(self.q_des)
        self.pose = (p, quat_from_mat(Rc))

    # ---------------- grasp ----------------
    def grasp_offset(self):
        if self.limp == "index":
            return 0.014
        if self.limp == "middle":
            return -0.014
        return 0.0

    def cube_yaw(self):
        o = self.obs["blocks"][self.task["target"]]
        Rb = mat_from_quat(o["quat"])
        # a horizontal face axis (the cube may have been tipped onto another face)
        ax = max((Rb[:, i] for i in range(3)), key=lambda v: np.hypot(v[0], v[1]) - abs(v[2]) * 10)
        return np.arctan2(ax[1], ax[0])

    def hand_cloud(self):
        """Hand surface points in the grasp frame while opening to half closed."""
        pts = []
        open_h = np.array([0, 0.25, 0, 0, 0, 0, 0.0])
        shut_f = np.array([0, 0, 0, 1.5, 0.4, 1.5, 0.4])
        for f in (0.0, 0.25, 0.5, 0.75):
            p, R = self.fk(self.q_nom, open_h + f * shut_f)
            mujoco.mj_forward(self.m, self.d)
            for g, v in self.hand_geoms:
                w = v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
                pts.append((w - p) @ R)
        return np.concatenate(pts)[::6]

    def bin_crowding(self, site_pos, R):
        """Penalty for fingers curling into a bin wall."""
        return sum(self.crowding(site_pos, R, np.array([xy[0], xy[1], self.table + 0.028]), 0.0,
                                 half=0.061, reach=0.24) for xy in self.robot.bin_xy.values())

    def crowding(self, site_pos, R, other, other_yaw, half=0.025, reach=0.2):
        """Penalty for how close the hand comes to another cube (or bin) when grasping here."""
        if np.linalg.norm(other[:2] - site_pos[:2]) > reach:
            return 0.0
        if self.cloud is None:
            self.cloud = self.hand_cloud()
        w = site_pos + self.cloud @ R.T
        low = w[w[:, 2] < other[2] + 0.033, :2] - other[:2]
        if len(low) == 0:
            return 0.0
        c, s = np.cos(other_yaw), np.sin(other_yaw)
        local = low @ np.array([[c, -s], [s, c]])
        dist = np.linalg.norm(np.maximum(np.abs(local) - half, 0), axis=1).min()
        return 160.0 * max(0.0, 0.014 - dist)

    def choose_yaw(self, cube, yaw, avoid):
        best = None
        # faces first; if neighbours are close, approaches turned off the face by up to 26 deg
        for k, off in [(k, o) for o in (0.0, 0.3, -0.3, 0.45, -0.45) for k in range(4)]:
            if off and best[0] < 0.9:
                break
            psi = wrap(yaw + k * np.pi / 2 + off)
            R = grasp_R(psi)
            pos = cube + np.array([0, 0, 0.008]) - 0.004 * R[:, 0] + self.grasp_offset() * R[:, 2]
            q, e1 = self.ik(pos, R, self.q_nom, 150)
            _, e2 = self.ik(pos + np.array([0, 0, 0.12]), R, q, 80)
            score = 0.35 * abs(wrap(psi + 0.2)) + 100 * max(0, e1 - 0.002) + 100 * max(0, e2 - 0.004)
            score += 0.2 * max(0, 0.3 - np.min(np.minimum(q - self.lo, self.hi - q)))
            score += 0.8 * abs(off) + sum(self.crowding(pos, R, o, oyaw) for o, oyaw in avoid)
            score += self.bin_crowding(pos, R)
            if best is None or score < best[0]:
                best = (score, psi)
        return best[1]

    def pick(self, attempt):
        tgt = self.task["target"]
        cube = self.cube()
        yaw = self.cube_yaw()
        avoid = [(self.cube(n), self.obs["blocks"][n]["yaw"]) for n in self.obs["blocks"] if n != tgt]
        psi = self.choose_yaw(cube, yaw, avoid)
        R = grasp_R(psi)
        h = [0.008, 0.004, 0.012, 0.006][attempt % 4]
        # if a bin wall is still in the way of the fingers, grasp the cube higher up
        probe_pos = cube + np.array([0, 0, 0.008]) - 0.004 * R[:, 0] + self.grasp_offset() * R[:, 2]
        if self.bin_crowding(probe_pos, R) > 0.3:
            h += 0.011

        def target(z):
            c = self.cube()
            return np.array([c[0], c[1], z]) - 0.004 * R[:, 0] + self.grasp_offset() * R[:, 2]

        yield from self.move(target(0.935), R, closure=0.0, speed=0.35, settle=False)
        yield from self.move(target(0.875), R, speed=0.25, tol=0.01)
        yield from self.move(target(self.cube()[2] + h), R, speed=0.15, tol=0.006)
        yield from self.hold(2)
        log("at grasp: site", self.site()[0].round(3), "cube", self.cube().round(3), "psi %.2f" % psi)
        yield from self.ramp_closure(1.0, 0.06)
        yield from self.hold(self.delay + 8)
        h_ = self.obs["qpos"][7:]
        if self.limp is None and h_[3] < 0.15 and h_[5] > 0.3:
            self.limp = "index"
            log("index finger limp (at grasp)")
        log("closed: hand", h_.round(2), "cube", self.cube().round(3))
        p = self.pose[0]
        yield from self.move(np.array([p[0], p[1], LIFT_Z]), R, speed=0.25, settle=False)
        yield from self.settle(0.015, 8)
        return self.holding()

    def holding(self):
        p, _ = self.site()
        c = self.cube()
        return c[2] > 0.85 and np.linalg.norm(c - p) < 0.085

    # ---------------- place ----------------
    def place(self):
        dest = self.task["destination"]
        bxy = np.array(self.robot.bin_xy[dest], float)
        psi = 0.1 if dest == "left" else -0.4
        R = grasp_R(psi)
        aim = bxy + 0.005 * R[:2, 0]     # keeps the opening thumb off the wall
        p, Rm = self.site()
        off = R @ (Rm.T @ (self.cube() - p))
        goal = np.array([aim[0] - off[0], aim[1] - off[1], LIFT_Z])
        yield from self.move(goal, R, speed=0.28, tol=0.02)
        if not self.holding():
            return False
        # correct using the observed cube position, then lower
        for z_cube, sp in ((0.895, 0.2), (0.852, 0.12)):
            c = self.cube()
            goal = self.pose[0].copy()
            goal[:2] += aim - c[:2]
            goal[2] += z_cube - c[2]
            goal[2] = max(goal[2], 0.835)
            yield from self.move(goal, R, speed=sp, tol=0.008)
            if not self.holding() and self.cube()[2] < 0.84:
                return False
        c = self.cube()
        if np.linalg.norm(c[:2] - aim) > 0.01:
            goal = self.pose[0].copy()
            goal[:2] += aim - c[:2]
            yield from self.move(goal, R, speed=0.1, tol=0.006)
        log("release: cube", self.cube().round(3), "bin", bxy)
        yield from self.ramp_closure(0.0, 0.07)
        yield from self.hold(self.delay + 5)
        p = self.pose[0].copy()
        p[2] = 0.96
        yield from self.move(p, R, speed=0.15, tol=0.02)
        return True

    def in_bin(self):
        dest = self.task["destination"]
        bxy = np.array(self.robot.bin_xy[dest])
        c = self.cube()
        return np.all(np.abs(c[:2] - bxy) < self.robot.bin_inner_half_size) and c[2] < self.table + 0.056

    def idle(self):
        yield from self.hold(1)

    def run(self):
        self.q_des = self.obs["arm_target"].copy()
        p, R = self.fk(self.q_des)
        self.pose = (p, quat_from_mat(R))
        yield from self.probe()
        attempt = 0
        hyps = None
        while True:
            if self.in_bin() and self.obs["closure"] < 0.05:
                yield self.emit()
                continue
            if attempt >= 2:
                # repeated failures: the calibration may be wrong, try the other values
                if hyps is None:
                    first = self.bias[0]
                    hyps = [first] + [b for b in (0.0, SHIFT8, -SHIFT8) if abs(b - first) > 0.05]
                self.set_bias(hyps[(attempt - 1) % 3])
            ok = yield from self.pick(attempt)
            attempt += 1
            if ok:
                yield from self.place()
                yield from self.hold(20)
                if self.in_bin():
                    continue
                log("not in bin, retry", self.cube().round(3))
            else:
                log("grasp failed t=%.2f cube" % self.obs["t"], self.cube().round(3))
            yield from self.ramp_closure(0.0, 0.07)
            yield from self.hold(self.delay)
            p = self.pose[0].copy()
            p[2] = 0.95
            yield from self.move(p, mat_from_quat(self.pose[1]), speed=0.25, settle=False)

    def act(self, obs):
        self.obs = obs
        if self.k == 0:
            self.home_target = np.array(obs["arm_target"]).copy()
            self.gen = self.run()
        elif not self.delay_known:
            # the first command moves the arm; count the steps until it is executed
            if np.abs(obs["arm_target"] - self.home_target).max() > 1e-4:
                self.delay = self.k - 1
                self.delay_known = True
                if self.delay:
                    log("command delay", self.delay)
            else:
                self.delay = max(0, self.k - 1)
        a = next(self.gen)
        self.k += 1
        return a
