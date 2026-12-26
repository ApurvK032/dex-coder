import numpy as np
import mujoco

DT = 0.04
D8 = np.radians(8.0)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def palm_down(psi):
    x = np.array([np.cos(psi), np.sin(psi), 0])
    y = np.array([0, 0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


def axis_angle(axis, ang):
    n = np.linalg.norm(axis)
    if n < 1e-9:
        return np.eye(3)
    a = axis / n
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def log_rot(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.zeros(3), 0.0
    return v / n, ang


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, robot.grasp_site)
        self.qa = np.array(robot.arm_qpos_adr)
        self.va = np.array(robot.arm_dof_adr)
        self.ha = np.array(robot.hand_qpos_adr)
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.home = np.array(robot.home_arm, float)
        self.table = robot.table_height
        self.hh = robot.block_half_size
        self.delta = np.zeros(7)     # sensor offset: sensed = true + delta
        self.hand_q = None
        self.cmd = None
        self.cl = 0.0
        self.obs = None
        self.gen = None
        self.fdisp = np.zeros(3)     # thumb, index, middle
        self.hand_geoms = []
        for g in range(self.m.ngeom):
            b = self.m.body(self.m.geom_bodyid[g]).name
            if (b.startswith("right_hand") or b.startswith("right_wrist")) and (
                    self.m.geom_contype[g] or self.m.geom_conaffinity[g]):
                self.hand_geoms.append(g)
        # private kinematic copy used for arm-against-body clearance checks
        self.body_names = [self.m.body(i).name for i in range(self.m.nbody)]
        self.trunk = {"torso_link", "pelvis", "waist_yaw_link", "waist_roll_link"}
        self.cm = robot.model
        for g in range(self.cm.ngeom):
            if self.body_names[self.cm.geom_bodyid[g]] in self.trunk:
                self.cm.geom_margin[g] = 0.005
        self.cd = mujoco.MjData(self.cm)

    def collides(self, q_true):
        d = self.cd
        d.qpos[self.qa] = q_true
        mujoco.mj_kinematics(self.cm, d)
        mujoco.mj_comPos(self.cm, d)
        mujoco.mj_collision(self.cm, d)
        n = 0
        for c in d.contact:
            a = self.body_names[self.cm.geom_bodyid[c.geom1]]
            b = self.body_names[self.cm.geom_bodyid[c.geom2]]
            for u, v in ((a, b), (b, a)):
                if (u.startswith("right_") and "hip" not in u and "shoulder_pitch" not in u
                        and "shoulder_roll" not in u and v in self.trunk):
                    n += 1
        return n

    # ------------------------------------------------------------ kinematics
    def _set(self, q_true):
        self.d.qpos[self.qa] = q_true
        if self.hand_q is not None:
            self.d.qpos[self.ha] = self.hand_q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q_true):
        self._set(q_true)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def lowest(self, q_true):
        self._set(q_true)
        z = 10.0
        for g in self.hand_geoms:
            R = self.d.geom_xmat[g].reshape(3, 3)
            p = self.d.geom_xpos[g]
            t = self.m.geom_type[g]
            if t == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.m.geom_dataid[g]
                a, n = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
                zz = (self.m.mesh_vert[a:a + n] @ R[2]).min() + p[2]
            else:
                zz = p[2] - self.m.geom_rbound[g]
            z = min(z, zz)
        return z

    def ik(self, pos, R, q0, iters=60, pref=None):
        pref = self.home if pref is None else pref
        q = np.array(q0, float)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        lo, hi = self.lo + 0.02, self.hi - 0.02
        # command = true + delta must also respect limits
        lo = np.maximum(lo, self.lo - self.delta + 0.01)
        hi = np.minimum(hi, self.hi - self.delta - 0.01)
        for _ in range(iters):
            self._set(q)
            p = self.d.site_xpos[self.sid]
            Rc = self.d.site_xmat[self.sid].reshape(3, 3)
            ep = pos - p
            eo = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
            e = np.hstack([ep, 0.3 * eo])
            if np.linalg.norm(e) < 2e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.va], 0.3 * jr[:, self.va]])
            Ji = J.T @ np.linalg.inv(J @ J.T + 2e-5 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.05 * (pref - q))
            n = np.abs(dq).max()
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, lo, hi)
        p, Rc = self.fk(q)
        err = np.linalg.norm(pos - p) + 0.1 * np.linalg.norm(log_rot(R @ Rc.T)[1])
        if iters >= 60 and self.collides(q):
            err += 0.05
        return q, err

    # ------------------------------------------------------------ primitives
    def out(self):
        return np.concatenate([self.cmd, [self.cl]])

    def step(self):
        """send current command, wait for the next observation"""
        yield self.out()

    def true_q(self):
        return self.obs["qpos"][:7] - self.delta

    def cmd_pose(self):
        return self.fk(self.cmd - self.delta)

    def move_joint(self, q_true, speed=0.05, closure_rate=None, closure=None):
        goal = np.clip(q_true + self.delta, self.lo, self.hi)
        start = self.cmd.copy()
        n = max(1, int(np.ceil(np.abs(goal - start).max() / speed)))
        for i in range(1, n + 1):
            self.cmd = start + (goal - start) * i / n
            if closure is not None:
                self.cl += np.clip(closure - self.cl, -0.08, 0.08)
            yield from self.step()

    def move_line(self, pos, R, speed=0.25, wspeed=1.5):
        p0, R0 = self.cmd_pose()
        axis, ang = log_rot(R @ R0.T)
        n = int(np.ceil(max(np.linalg.norm(pos - p0) / (speed * DT), ang / (wspeed * DT), 1)))
        q = self.cmd - self.delta
        for i in range(1, n + 1):
            s = i / n
            q, _ = self.ik(p0 + (pos - p0) * s, axis_angle(axis, ang * s) @ R0, q, iters=12 if i < n else 60)
            goal = np.clip(q + self.delta, self.lo, self.hi)
            while True:
                dq = goal - self.cmd
                m = np.abs(dq).max()
                if m > 0.075:
                    self.cmd = self.cmd + dq * 0.075 / m
                    yield from self.step()
                else:
                    self.cmd = goal
                    yield from self.step()
                    break

    def move_path(self, q_goal, pos, R, speed=0.25):
        """cartesian straight line that ends in the arm posture q_goal (keeps height)"""
        p0, R0 = self.cmd_pose()
        q_start = self.cmd - self.delta
        axis, ang = log_rot(R @ R0.T)
        n = int(np.ceil(max(np.linalg.norm(pos - p0) / (speed * DT), ang / (1.3 * DT),
                            np.abs(q_goal - q_start).max() / 0.05, 1)))
        q = q_start
        for i in range(1, n + 1):
            s = i / n
            pref = q_start + (q_goal - q_start) * s
            q, _ = self.ik(p0 + (pos - p0) * s, axis_angle(axis, ang * s) @ R0, 0.5 * (q + pref),
                           iters=15, pref=pref)
            goal = np.clip(q + self.delta, self.lo, self.hi)
            while True:
                dq = goal - self.cmd
                m = np.abs(dq).max()
                if m > 0.075:
                    self.cmd = self.cmd + dq * 0.075 / m
                    yield from self.step()
                else:
                    self.cmd = goal
                    yield from self.step()
                    break

    def arrived(self, tol=0.008):
        o = self.obs
        return (np.abs(o["arm_target"] - self.cmd).max() < 2e-3 and
                np.abs(o["qpos"][:7] - self.cmd).max() < tol and
                np.abs(o["qvel"][:7]).max() < 0.12)

    def settle(self, timeout=1.6, tol=0.008, extra=1):
        n = 0
        good = 0
        while n * DT < timeout:
            yield from self.step()
            n += 1
            good = good + 1 if self.arrived(tol) else 0
            if good > extra:
                return

    def set_closure(self, target, rate=0.08, hold=4, timeout=2.0):
        while abs(self.cl - target) > 1e-6:
            self.cl += np.clip(target - self.cl, -rate, rate)
            yield from self.step()
        n = 0
        k = 0
        while n * DT < timeout and k < hold:
            yield from self.step()
            n += 1
            if abs(self.obs["closure"] - target) < 0.02:
                k += 1

    # ------------------------------------------------------------ calibration
    def calibrate(self):
        o = self.obs
        d0 = o["qpos"][:7] - self.home
        big = np.abs(d0) > 0.05
        self.delta = np.where(big, d0, 0.0)
        known = bool(big.any())
        print("start offset", np.round(np.degrees(d0), 2))

        psi = np.radians(-28)
        R = palm_down(psi)
        start = np.array([0.275, -0.41, self.table + 0.11])
        if known:
            # offset is visible at start: only test the fingers
            yield from self.finger_test()
            return
        q, _ = self.ik(start, R, self.home, iters=150)
        # move to the tap point while testing the fingers
        goal = np.clip(q + self.delta, self.lo, self.hi)
        s0 = self.cmd.copy()
        n = max(16, int(np.ceil(np.abs(goal - s0).max() / 0.06)))
        for i in range(n):
            self.cmd = s0 + (goal - s0) * (i + 1) / n
            self.cl = 0.75 if i < 8 else max(0.0, self.cl - 0.15)
            yield from self.step()
        self.cl = 0.0
        yield from self.settle(timeout=1.5, tol=0.01, extra=0)

        # tap the table
        base = []
        speed = 0.05
        z = start[2]
        q = self.cmd - self.delta
        hist = []
        contact = None
        moving = 0
        hits = 0
        while z > self.table - 0.05:
            z -= speed * DT
            q, _ = self.ik(np.array([start[0], start[1], z]), R, q, iters=8)
            self.cmd = np.clip(q + self.delta, self.lo, self.hi)
            yield from self.step()
            o = self.obs
            pt, _ = self.fk(o["arm_target"] - self.delta)
            pm, _ = self.fk(o["qpos"][:7] - self.delta)
            defl = pm[2] - pt[2]
            if abs(o["arm_target"] - s0).max() > 0 and abs(o["arm_target"] - goal).max() > 1e-4:
                moving += 1
            hist.append(o["qpos"][:7].copy())
            if 5 <= moving < 12:
                base.append(defl)
            elif moving >= 12:
                # several samples in a row, so that sensor noise cannot fake a touch
                hits = hits + 1 if defl - np.median(base) > 0.004 else 0
                if hits >= 3:
                    contact = np.mean(hist[-3:], axis=0)
                    break
        if contact is not None:
            ds = np.radians(np.linspace(-14, 14, 281))
            vals = []
            for dd in ds:
                e = self.delta.copy()
                e[0] += dd
                vals.append(abs(self.lowest(contact - e) - self.table))
            best = ds[int(np.argmin(vals))]
            print("tap: shoulder offset estimate %.2f deg" % np.degrees(best))
            if abs(best) < np.radians(2.5):
                best = 0.0
            elif abs(abs(best) - D8) < np.radians(2.0):
                best = np.sign(best) * D8
            self.delta[0] += best
        else:
            print("tap: no contact found")
        # go back up
        p, _ = self.cmd_pose()
        yield from self.move_line(np.array([p[0], p[1], self.table + 0.12]), R, speed=0.3)

    def finger_test(self):
        for i in range(8):
            self.cl = 0.75
            yield from self.step()
        for i in range(30):
            yield from self.step()
            if self.obs["closure"] > 0.7 and i > 2:
                break
        yield from self.set_closure(0.0, rate=0.15, hold=1)

    # ------------------------------------------------------------ task
    def block(self, name):
        b = self.obs["blocks"][name]
        return b["pos"].copy(), quat_mat(b["quat"])

    def choose_grasp(self, name, shift, variant):
        p, Rb = self.block(name)
        # yaw of a horizontal face normal
        k = int(np.argmin(np.abs(Rb[2])))
        yaw = np.arctan2(Rb[1, k], Rb[0, k])
        others = [self.block(n)[0] for n in self.obs["blocks"] if n != name]
        cands = []
        for i in range(-4, 5):
            psi = yaw + i * np.pi / 2
            if not (np.radians(-75) <= psi <= np.radians(95)):
                continue
            R = palm_down(psi)
            gp = self.grasp_pos(p, R, shift, 0.006)
            _, e1 = self.ik(gp, R, self.home, iters=80)
            _, e2 = self.ik(gp + [0, 0, 0.11], R, self.home, iters=80)
            cost = 1000 * max(e1, e2) + abs(psi - np.radians(8))
            # fingers reaching into a bin wall
            in_bin = 0
            for xh in (0.06, 0.085):
                for zh in (-0.035, 0.035):
                    w = gp + R[:, 0] * xh + R[:, 2] * zh
                    for bxy in self.r.bin_xy.values():
                        if np.abs(w[:2] - np.array(bxy)).max() < self.r.bin_inner_half_size + 0.012:
                            cost += 0.4
                            in_bin += 1
            for op in others:
                h = R.T @ (op - p)
                dz = op[2] - p[2]
                if dz > -0.03:
                    if 0.02 < h[0] < 0.125 and abs(h[2]) < 0.07:
                        cost += 0.3 + 1.0 * max(0, 0.125 - h[0]) / 0.04
                    if -0.11 < h[0] < -0.01 and abs(h[2]) < 0.065:
                        cost += 1.5
            cands.append((cost, psi, in_bin))
        cands.sort()
        self.precurl = 0.0
        if not cands:
            return np.radians(10)
        c = cands[0]
        if variant % 2 and len(cands) > 1 and cands[1][0] < 12:
            c = cands[1]
        # pre-curl only when a bin wall is in the way of the outstretched fingers
        self.precurl = 0.3 if c[2] else 0.0
        return c[1]

    def grasp_pos(self, block_pos, R, shift, dz):
        # block sits at z_hand = -shift relative to the grasp site
        return block_pos + R[:, 2] * shift + np.array([0, 0, dz])

    def travel_z(self):
        top = max(self.block(n)[0][2] for n in self.obs["blocks"] if n != self.task["target"])
        return max(self.table + 0.13, top + 0.095)

    def run(self):
        self.cmd = np.array(self.obs["arm_target"], float)
        self.cl = float(self.obs["closure"])
        self.hand_q = self.obs["qpos"][7:].copy()
        yield from self.calibrate()

        limp_t, limp_i, limp_m = self.fdisp < 0.25
        print("finger travel", np.round(self.fdisp, 2), "delta(deg)", np.round(np.degrees(self.delta), 1))
        base_shift = 0.0
        if limp_i and not limp_m:
            base_shift = 0.015
        elif limp_m and not limp_i:
            base_shift = -0.015

        tgt, dst = self.task["target"], self.task["destination"]
        attempt = 0
        # (height above block centre, extra lateral shift, yaw variant)
        variants = [(0.006, 0.0, 0), (0.004, 0.0, 0), (0.008, 0.0, 1), (0.002, 0.006, 0),
                    (0.002, -0.006, 1), (0.014, 0.0, 0), (-0.004, 0.0, 0)]
        while True:
            dz, extra, var = variants[attempt % len(variants)]
            attempt += 1
            shift = base_shift + extra * (1 if base_shift >= 0 else -1)
            ok = yield from self.pick(tgt, shift, dz, var)
            print("t=%.2f pick %d ok=%s" % (self.obs["t"], attempt, ok))
            if not ok:
                continue
            ok = yield from self.place(tgt, dst)
            print("t=%.2f place ok=%s" % (self.obs["t"], ok))
            if ok:
                # stay still and let the judge count
                for _ in range(40):
                    yield from self.step()
                    if not self.stacked(tgt, dst):
                        break
                while self.stacked(tgt, dst):
                    yield from self.step()

    def stacked(self, tgt, dst):
        a, _ = self.block(tgt)
        b, _ = self.block(dst)
        return np.linalg.norm(a[:2] - b[:2]) < 0.02 and abs(a[2] - b[2] - 2 * self.hh) < 0.01

    def pick(self, tgt, shift, dz, var):
        if self.cl > 0.02:
            yield from self.set_closure(0.0, rate=0.08, hold=2)
        p, R0 = self.cmd_pose()
        zt = self.travel_z()
        if p[2] < zt - 0.02:
            yield from self.move_line(np.array([p[0], p[1], zt]), R0, speed=0.25)
        bp, _ = self.block(tgt)
        if bp[2] < self.table - 0.02:
            yield from self.step()
            return False
        psi = self.choose_grasp(tgt, shift, var)
        R = palm_down(psi)
        above = self.grasp_pos(bp, R, shift, dz)
        above[2] = max(zt, bp[2] + 0.095)
        q, _ = self.ik(above, R, self.home, iters=100)
        yield from self.move_path(q, above, R, speed=0.3)
        yield from self.settle(timeout=1.2, tol=0.02, extra=0)
        bp, _ = self.block(tgt)
        goal = self.grasp_pos(bp, R, shift, dz)
        # pre-curl the fingers: they then reach less far past the cube (bins, neighbours)
        yield from self.set_closure(self.precurl, rate=0.08, hold=0)
        yield from self.move_line(goal + [0, 0, 0.045], R, speed=0.2)
        yield from self.move_line(goal, R, speed=0.12)
        yield from self.settle(timeout=1.4, tol=0.006, extra=1)
        # sag / obstruction compensation
        pm, _ = self.fk(self.true_q())
        err = goal - pm
        if np.linalg.norm(err) > 0.006:
            print("grasp pose error", np.round(err, 3))
            yield from self.move_line(goal + np.clip(err, -0.015, 0.015), R, speed=0.08)
            yield from self.settle(timeout=0.8, extra=0)
        yield from self.set_closure(1.0, rate=0.07, hold=6)
        p, _ = self.cmd_pose()
        yield from self.move_line(np.array([p[0], p[1], max(zt, p[2] + 0.09)]), R, speed=0.2)
        yield from self.settle(timeout=1.0, tol=0.02, extra=0)
        return self.holding(tgt)

    def holding(self, tgt):
        bp, _ = self.block(tgt)
        pm, _ = self.fk(self.true_q())
        return bp[2] > self.table + self.hh + 0.025 and np.linalg.norm(bp - pm) < 0.048

    def plan_place(self, tgt, cube_goal, psi):
        """hand pose that brings the held cube (flat) to cube_goal"""
        pm, Rm = self.fk(self.true_q())
        bp, Rb = self.block(tgt)
        r_h = Rm.T @ (bp - pm)
        Rrel = Rm.T @ Rb
        R = palm_down(psi)
        Rc = R @ Rrel
        k = int(np.argmax(np.abs(Rc[2])))
        up = Rc[:, k] * np.sign(Rc[2, k])
        axis = np.cross(up, [0, 0, 1.0])
        ang = np.arccos(np.clip(up[2], -1, 1))
        if ang < np.radians(40):
            R = axis_angle(axis, ang) @ R
        return cube_goal - R @ r_h, R

    def place(self, tgt, dst):
        dp, _ = self.block(dst)
        goal = dp + [0, 0, 2 * self.hh + 0.04]
        best = None
        for deg in [10, 20, 30, 0, 45, -10, -25, 60]:
            ps = np.radians(deg)
            pos, R = self.plan_place(tgt, goal, ps)
            q1, e1 = self.ik(pos, R, self.home, iters=80)
            _, e2 = self.ik(pos - [0, 0, 0.04], R, q1, iters=60)
            e = max(e1, e2)
            if best is None or e < best[0]:
                best = (e, q1, pos, R)
            if e < 0.004:
                break
        yield from self.move_path(best[1], best[2], best[3], speed=0.25)
        yield from self.settle(timeout=1.4, tol=0.012, extra=0)
        if not self.holding(tgt):
            return False
        # visual servoing on the cube pose
        p_cmd, R_cmd = self.cmd_pose()
        for it, height in enumerate([0.022, 0.022, 0.002, 0.002]):
            dp, _ = self.block(dst)
            bp, Rb = self.block(tgt)
            goal = dp + [0, 0, 2 * self.hh + height]
            err = goal - bp
            k = int(np.argmax(np.abs(Rb[2])))
            up = Rb[:, k] * np.sign(Rb[2, k])
            tilt = np.arccos(np.clip(up[2], -1, 1))
            if it == 3 and np.linalg.norm(err[:2]) < 0.006 and abs(err[2]) < 0.004 and tilt < 0.08:
                break
            pm, Rm = self.fk(self.true_q())
            R_new = R_cmd
            if 0.02 < tilt < np.radians(40):
                A = axis_angle(np.cross(up, [0, 0, 1.0]), tilt)
                R_new = A @ R_cmd
                # rotating about the hand moves the cube; compensate
                r = bp - pm
                err = goal - (pm + A @ r)
            p_new = p_cmd + np.clip(err, -0.08, 0.08)
            yield from self.move_line(p_new, R_new, speed=0.2 if it == 0 else 0.08, wspeed=1.0)
            yield from self.settle(timeout=1.2, tol=0.006, extra=1)
            p_cmd, R_cmd = self.cmd_pose()
            if not self.holding_any(tgt):
                return False
        yield from self.set_closure(0.0, rate=0.05, hold=3)
        p, R = self.cmd_pose()
        yield from self.move_line(p + [0, 0, 0.035], R, speed=0.1)
        yield from self.move_line(p + [0, 0, 0.11], R, speed=0.2)
        yield from self.settle(timeout=0.8, tol=0.02, extra=0)
        return self.stacked(tgt, dst)

    def holding_any(self, tgt):
        bp, _ = self.block(tgt)
        pm, _ = self.fk(self.true_q())
        return np.linalg.norm(bp - pm) < 0.075

    # ------------------------------------------------------------ interface
    def act(self, obs):
        self.obs = obs
        self.hand_q = obs["qpos"][7:].copy()
        q = obs["qpos"][7:]
        disp = np.array([abs(q[1] - 0.25) + abs(q[2]), abs(q[3]) + abs(q[4]), abs(q[5]) + abs(q[6])])
        if obs["t"] < 4.0:
            self.fdisp = np.maximum(self.fdisp, disp)
        if self.gen is None:
            self.gen = self.run()
        return next(self.gen)
