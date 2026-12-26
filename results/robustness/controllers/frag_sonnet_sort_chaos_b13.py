import numpy as np
import mujoco

E0 = np.array([1.0, 0, 0, 0, 0, 0, 0])
PSI_PREF = -0.15
FAULT_OFFSET = np.deg2rad(8.0)
PRESHAPE = 0.26


class Controller:
    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.site = m.site(robot.grasp_site).id
        self.aq = np.array(robot.arm_qpos_adr)
        self.ad = np.array(robot.arm_dof_adr)
        self.hq = np.array(robot.hand_qpos_adr)
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.home = np.array(robot.home_arm, float)
        self.dt = robot.control_dt
        self.table = robot.table_height
        self.half = robot.block_half_size
        self.delta = 0.0          # shoulder sensor offset (measured - true)
        self.limp = set()         # limp fingers
        self.qc = self.home.copy()  # commanded pose, true joint coordinates
        self.closure = 0.0
        self.sent = []
        self.delay = 0
        self.obs = None
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        # collision geometry of the hand, for the table touch probe
        self.hand_geoms = []
        for g in range(m.ngeom):
            body = m.body(m.geom_bodyid[g]).name
            if not (body.startswith("right_hand") or body.startswith("right_wrist")):
                continue
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            t = m.geom_type[g]
            if t == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                v = np.array(m.mesh_vert[a:a + n])
            else:
                s = m.geom_size[g]
                v = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * s
            self.hand_geoms.append((g, body, v))
        self.gen = self.script()
        self.started = False

    # ------------------------------------------------------------------ basics
    def act(self, obs):
        self.obs = obs
        self._estimate_delay()
        if not self.started:
            self.started = True
            next(self.gen)
        try:
            self.gen.send(None)
        except StopIteration:
            self.gen = self.idle()
            next(self.gen)
        action = np.r_[np.clip(self.qc + self.delta * E0, self.lo, self.hi), self.closure]
        self.sent.append(action.copy())
        return action

    def _estimate_delay(self):
        if len(self.sent) < 3:
            return
        tgt = np.array(self.obs["arm_target"])
        hist = np.array(self.sent[-20:])[:, :7]
        if np.ptp(hist, axis=0).max() < 0.05:
            return
        err = np.abs(hist - tgt).max(axis=1)
        k = int(np.argmin(err[::-1]))
        if err[::-1][k] < 1e-3:
            self.delay = k

    def idle(self):
        while True:
            yield

    def q_true(self):
        return np.array(self.obs["qpos"][:7]) - self.delta * E0

    def fingers(self):
        return np.array(self.obs["qpos"][7:14])

    def fk(self, q, fingers=None):
        d = self.d
        d.qpos[self.aq] = q
        d.qpos[self.hq] = self.fingers() if fingers is None else fingers
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=12):
        q = q0.copy()
        qt = np.zeros(4)
        w = np.zeros(3)
        err = None
        for _ in range(iters):
            pc, Rc = self.fk(q)
            mujoco.mju_mat2Quat(qt, (R @ Rc.T).flatten())
            mujoco.mju_quat2Vel(w, qt, 1.0)
            err = np.r_[p - pc, 0.25 * w]
            if np.abs(err).max() < 3e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.site)
            J = np.vstack([self.jacp[:, self.ad], 0.25 * self.jacr[:, self.ad]])
            lo, hi = self.lo + 0.01, self.hi - 0.01
            free = np.ones(7)
            for _ in range(3):
                Jf = J * free
                Jp = Jf.T @ np.linalg.inv(Jf @ Jf.T + 2e-5 * np.eye(6))
                dq = Jp @ err + (np.eye(7) - Jp @ Jf) @ (0.03 * (self.home - q) * free)
                n = np.abs(dq).max()
                if n > 0.25:
                    dq *= 0.25 / n
                # joints pushed past a limit are locked and the others take over
                out = ((q + dq < lo) | (q + dq > hi)) & (free > 0)
                if not out.any():
                    break
                free[out] = 0
            q = np.clip(q + dq, lo, hi)
        return q, err

    def rot(self, psi, tilt=0.0):
        x = np.array([np.cos(psi), np.sin(psi), 0.0])
        y = np.array([0.0, 0.0, -1.0])
        z = np.cross(x, y)
        R = np.column_stack([x, y, z])
        return R

    # ------------------------------------------------------------------ motion
    def move(self, p, R, speed=0.25, closure=None, settle=True, tol=0.012, wspeed=1.8):
        p0, R0 = self.fk(self.qc)
        qt = np.zeros(4)
        w = np.zeros(3)
        mujoco.mju_mat2Quat(qt, (R @ R0.T).flatten())
        mujoco.mju_quat2Vel(w, qt, 1.0)
        dist = np.linalg.norm(p - p0)
        ang = np.linalg.norm(w)
        n = max(1, int(np.ceil(max(dist / speed, ang / wspeed) / self.dt)))
        # final solution first, so that the path ends exactly there
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s) * 0.5 + s * 0.5
            Ri = self.rot_interp(R0, w, s)
            q, _ = self.ik(p0 + s * (p - p0), Ri, self.qc)
            self.qc = self.qc + np.clip(q - self.qc, -0.075, 0.075)
            if closure is not None:
                self.closure = closure
            yield
        for _ in range(8):
            q, _ = self.ik(p, R, self.qc)
            if np.abs(q - self.qc).max() < 0.004:
                break
            self.qc = self.qc + np.clip(q - self.qc, -0.075, 0.075)
            yield
        if settle:
            yield from self.settle(tol)

    def solve(self, p, R, seeds=None):
        """IK for a free-space goal; returns (q, error)."""
        best = None
        for s in ([self.home, self.qc] if seeds is None else seeds):
            q, err = self.ik(p, R, s, iters=60)
            e = np.abs(err).max()
            if best is None or e < best[0] - 0.002:
                best = (e, q)
        return best[1], best[0]

    def self_collision(self, q):
        """does the arm at q run into the body, table or a bin?"""
        self.fk(q)
        mujoco.mj_collision(self.m, self.d)
        for k in range(self.d.ncon):
            con = self.d.contact[k]
            if con.dist > -0.005:
                continue
            a = self.m.body(self.m.geom_bodyid[con.geom1]).name
            b = self.m.body(self.m.geom_bodyid[con.geom2]).name
            arm = ("right_shoulder", "right_elbow", "right_wrist", "right_hand")
            if a.startswith(arm) != b.startswith(arm) and "block" not in a + b:
                return True
        return False

    def move_joint(self, q, speed=1.2, closure=None, settle=True, tol=0.012):
        q0 = self.qc.copy()
        dist = np.abs(q - q0).max()
        n = max(1, int(np.ceil(1.15 * dist / speed / self.dt)))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s) * 0.5 + s * 0.5
            self.qc = self.qc + np.clip(q0 + s * (q - q0) - self.qc, -0.078, 0.078)
            if closure is not None:
                self.closure = closure
            yield
        if settle:
            yield from self.settle(tol)

    def rot_interp(self, R0, w, s):
        ang = np.linalg.norm(w)
        if ang < 1e-6:
            return R0
        qt = np.zeros(4)
        mat = np.zeros(9)
        mujoco.mju_axisAngle2Quat(qt, w / ang, ang * s)
        mujoco.mju_quat2Mat(mat, qt)
        return mat.reshape(3, 3) @ R0

    def settle(self, tol=0.012, max_steps=35):
        yield
        for _ in range(max_steps):
            v = np.abs(np.array(self.obs["qvel"][:7])).max()
            if np.abs(self.q_true() - self.qc).max() < tol and v < 0.15:
                return
            yield

    def wait(self, seconds):
        for _ in range(int(round(seconds / self.dt))):
            yield

    def ramp_closure(self, goal, seconds):
        c0 = self.closure
        n = max(1, int(round(seconds / self.dt)))
        for i in range(1, n + 1):
            self.closure = c0 + (goal - c0) * i / n
            yield

    # ------------------------------------------------------------------ probe
    def lowest_point(self, q, fingers):
        self.fk(q, fingers)
        low = 10.0
        for g, body, v in self.hand_geoms:
            if any(f in body for f in self.limp):
                continue
            Rg = self.d.geom_xmat[g].reshape(3, 3)
            z = (v @ Rg[2]).min() + self.d.geom_xpos[g][2]
            low = min(low, z)
        return low

    def probe(self):
        R = self.rot(-0.7)
        hi = np.array([0.27, -0.42, 0.90])
        # test the fingers on the way there
        yield from self.move(hi, R, speed=0.35, closure=0.25, settle=True)
        yield from self.wait(0.2 + self.delay * self.dt)
        q = self.fingers()
        if abs(q[3]) + abs(q[4]) < 0.35:
            self.limp.add("index")
        if abs(q[5]) + abs(q[6]) < 0.35:
            self.limp.add("middle")
        yield from self.ramp_closure(0.0, 0.25)
        yield from self.settle()
        speed = 0.05 if self.delay < 3 else 0.035
        z = hi[2]
        hits = 0
        found = False
        steps = 0
        while z > 0.745:
            z -= speed * self.dt
            q, _ = self.ik(np.array([hi[0], hi[1], z]), R, self.qc)
            self.qc = q
            yield
            steps += 1
            pm, _ = self.fk(self.q_true())
            pt, _ = self.fk(np.array(self.obs["arm_target"]) - self.delta * E0)
            hits = hits + 1 if pm[2] - pt[2] > 0.0055 else 0
            if hits >= 2:
                found = True
                break
        if found:
            qm = np.array(self.obs["qpos"][:7])
            fm = self.fingers()
            lo, hi_d = -0.3, 0.3
            f = lambda dlt: self.lowest_point(qm - dlt * E0, fm) - self.table
            flo, fhi = f(lo), f(hi_d)
            if flo * fhi < 0:
                for _ in range(30):
                    mid = 0.5 * (lo + hi_d)
                    fm_ = f(mid)
                    if fm_ * flo > 0:
                        lo, flo = mid, fm_
                    else:
                        hi_d = mid
                est = 0.5 * (lo + hi_d)
            else:
                est = 0.0
        else:
            est = 0.0
        print("probe: found", found, "estimate deg", round(float(np.rad2deg(est)), 2),
              "delay", self.delay, "limp", sorted(self.limp))
        if abs(est) < np.deg2rad(3.5):
            new = 0.0
        elif abs(abs(est) - FAULT_OFFSET) < np.deg2rad(2.5):
            new = np.sign(est) * FAULT_OFFSET
        else:
            new = est
        qm_cmd = self.qc + self.delta * E0
        self.delta = new
        self.qc = qm_cmd - self.delta * E0
        cur, _ = self.fk(self.qc)
        yield from self.move(np.array([cur[0], cur[1], 0.91]), R, speed=0.2, settle=False)

    # ------------------------------------------------------------------ task
    def cube(self, name=None):
        name = name or self.task["target"]
        return np.array(self.obs["blocks"][name]["pos"])

    def in_bin(self):
        c = self.cube()
        b = self.robot.bin_xy[self.task["destination"]]
        h = self.robot.bin_inner_half_size
        return abs(c[0] - b[0]) < h and abs(c[1] - b[1]) < h and c[2] < self.table + 0.06

    def plan_grasp(self, attempt):
        name = self.task["target"]
        c = self.cube()
        yaw = self.obs["blocks"][name]["yaw"]
        others = [self.cube(n) for n in self.obs["blocks"] if n != name]
        best = None
        for k in range(-2, 3):
            psi = (yaw + k * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
            psi = (yaw % (np.pi / 2)) + k * np.pi / 2
            if psi < -1.3 or psi > 1.9:
                continue
            R = self.rot(psi)
            x, zax = R[:, 0], R[:, 2]
            off = np.array([0.0, 0.0, 0.01])
            if "index" in self.limp:
                off = off + 0.016 * zax
            if "middle" in self.limp:
                off = off - 0.016 * zax
            p = c + off
            q, err = self.ik(p, R, self.home, iters=80)
            q2, err2 = self.ik(p + [0, 0, 0.1], R, q, iters=60)
            cost = (100 * (np.abs(err).max() + np.abs(err2).max()) + 0.35 * abs(psi - PSI_PREF)
                    + 3 * self.self_collision(q))
            for o in others:
                rel = o - c
                a, b = rel @ x, rel @ zax
                if abs(b) < 0.07 and -0.12 < a < 0.0:
                    cost += 2.0 * (0.12 + a) / 0.12 + 0.3
                if abs(b) < 0.085 and 0.0 <= a < 0.13:
                    cost += 2.0 * (0.13 - a) / 0.13 + 0.4
            # the curling fingers must not come down on a bin wall
            reach = self.robot.bin_inner_half_size + self.robot.bin_wall_thickness + 0.01
            hit = False
            for along in (0.06, 0.085):
                for side in (-0.03, 0.03):
                    tip = c + along * x + side * zax
                    for bxy in self.robot.bin_xy.values():
                        hit = hit or (abs(tip[0] - bxy[0]) < reach and abs(tip[1] - bxy[1]) < reach)
            if hit:
                cost += 0.8
            if best is None or cost < best[0]:
                best = (cost, psi, R, off, hit)
        # if a bin is just ahead of the cube, curl further so the fingertips stay short of it
        self.preshape = 0.34 if best[4] else PRESHAPE
        return best[1], best[2], best[3]

    def grasp(self, attempt):
        psi, R, off = self.plan_grasp(attempt)
        # search pattern for retries, in the hand frame (along fingers, sideways, up)
        pattern = [(0, 0, 0), (0.0, 0, -0.008), (0.018, 0, -0.005), (-0.018, 0, -0.005),
                   (0, 0.018, -0.005), (0, -0.018, -0.005), (0.035, 0, 0), (-0.035, 0, 0),
                   (0, 0.035, 0), (0, -0.035, 0)]
        a, b, u = pattern[attempt % len(pattern)]
        off = off + a * R[:, 0] + b * R[:, 2] + np.array([0, 0, u])
        c = self.cube()
        # solve the grasp pose first so that the hover pose is on the same IK branch
        qg, _ = self.solve(c + off, R, seeds=[self.home])
        q, _ = self.solve(c + off + [0, 0, 0.11], R, seeds=[qg])
        # fingers are pre-curled so that closing does not sweep far ahead of the cube
        yield from self.move_joint(q, speed=1.2, closure=self.preshape)
        c = self.cube()
        yield from self.move(c + off + [0, 0, 0.04], R, speed=0.15, settle=False)
        yield from self.move(c + off, R, speed=0.08, tol=0.008)
        yield from self.ramp_closure(1.0, 0.9)
        yield from self.wait(0.25 + self.delay * self.dt)
        p, _ = self.fk(self.qc)
        yield from self.move(p + [0, 0, 0.13], R, speed=0.18)
        return psi

    def in_hand(self):
        """cube position in the measured hand frame"""
        p, R = self.fk(self.q_true())
        return R.T @ (self.cube() - p)

    def holding(self):
        return (self.cube()[2] > self.table + 0.05
                and np.linalg.norm(self.in_hand() - self.held) < 0.035)

    def place(self, psi):
        b = self.robot.bin_xy[self.task["destination"]]
        h = self.in_hand()
        goal = np.array([b[0], b[1], 0.935])
        # choose a comfortably reachable hand yaw over the bin
        best = None
        for cand in [psi, -0.3, 0.0, 0.3, 0.6, -0.6]:
            R = self.rot(cand)
            q2, e2 = self.solve(goal - R @ h - [0, 0, 0.065], R, seeds=[self.home])
            q, e = self.solve(goal - R @ h, R, seeds=[q2])
            cost = (100 * (e + e2) + 0.1 * abs(cand - psi) + 0.3 * np.linalg.norm(q2 - self.home)
                    + 5 * (self.self_collision(q2) + self.self_collision(q)))
            if best is None or cost < best[0]:
                best = (cost, R, q)
        _, R, q = best
        yield from self.move_joint(q, speed=1.1, tol=0.02)
        if not self.holding():
            return False
        for z, spd in ((0.93, 0.1), (0.868, 0.1)):
            goal = np.array([b[0], b[1], z])
            p, _ = self.fk(self.qc)
            target = p + (goal - self.cube())
            yield from self.move(target, R, speed=spd)
            if not self.holding():
                return False
        for _ in range(2):
            err = np.array([b[0], b[1], 0.868]) - self.cube()
            if np.linalg.norm(err[:2]) < 0.012:
                break
            p, _ = self.fk(self.qc)
            yield from self.move(p + err, R, speed=0.08)
        yield from self.ramp_closure(0.0, 0.6)
        yield from self.wait(0.4 + self.delay * self.dt)
        p, _ = self.fk(self.qc)
        yield from self.move(p + [0, 0, 0.09], R, speed=0.15, settle=False)
        yield from self.wait(0.8)
        return True

    def script(self):
        yield
        yield from self.probe()
        attempt = 0
        while True:
            if self.in_bin():
                self.closure = 0.0
                yield
                continue
            if self.cube()[2] < self.table - 0.05:
                yield
                continue
            psi = yield from self.grasp(attempt)
            attempt += 1
            self.held = self.in_hand()
            if not (self.cube()[2] > self.table + 0.07 and np.linalg.norm(self.held) < 0.1):
                print("grasp failed at t=%.2f, cube" % self.obs["t"], np.round(self.cube(), 3))
                yield from self.ramp_closure(0.0, 0.4)
                p, R = self.fk(self.qc)
                yield from self.move(p + [0, 0, 0.04], R, speed=0.2, settle=False)
                continue
            ok = yield from self.place(psi)
            if not ok:
                print("lost cube during transport at t=%.2f" % self.obs["t"], np.round(self.cube(), 3))
                yield from self.ramp_closure(0.0, 0.4)
                p, R = self.fk(self.qc)
                yield from self.move(p + [0, 0, 0.08], R, speed=0.2, settle=False)
            elif not self.in_bin():
                print("not in bin after release", np.round(self.cube(), 3))
