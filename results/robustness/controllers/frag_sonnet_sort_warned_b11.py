"""Pick a cube and place it in a bin with a possibly faulty G1 right arm.

Faults handled: shoulder-pitch sensor offset (measured by touching the table),
late commands (open-loop command stream + wait for arrival), limp index/middle
finger (probe, then shift the grasp toward the healthy finger), stuck arm joint
(excluded from IK), and general errors (retries, closed loop on cube poses).
"""
import mujoco
import numpy as np

COLORS = ("red", "green", "blue")
DOWN = np.array([0.0, 0.0, -1.0])


def rot_z_hand(psi):
    """Palm-down hand orientation with fingers pointing along yaw psi."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    z = np.array([-np.sin(psi), np.cos(psi), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(v)
    if n < 1e-9:
        return np.zeros(3)
    return v / n * ang


def expm(w):
    a = np.linalg.norm(w)
    if a < 1e-9:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def finger_targets(c):
    f = min(1.0, c / 0.5)
    t = max(0.0, (c - 0.5) / 0.5)
    thumb = np.array([0, 0.25, 0]) + t * np.array([0, -0.75, -0.4])
    return np.concatenate([thumb, f * np.array([1.5, 0.4, 1.5, 0.4])])


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        m = self.m = robot.model
        self.d = mujoco.MjData(m)
        self.sid = m.site(robot.grasp_site).id
        self.delta = np.zeros(7)  # true joint angle = reported + delta
        self.lo = robot.arm_lower.copy()
        self.up = robot.arm_upper.copy()
        self.up[1] = 0.0  # beyond this the upper arm hits the torso
        self.stuck = np.zeros(7, dtype=bool)
        self.limp_index = False
        self.limp_middle = False
        self.target = task["target"]
        self.dest = task["destination"]
        self.cmd = None
        self.closure = 0.0
        self.obs = None
        self.hand_q = np.array([0, 0.25, 0, 0, 0, 0, 0.0])
        self.geoms = [
            g for g in range(m.ngeom)
            if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(("right_hand", "right_wrist"))
        ]
        self.gen = None

    # ------------------------------------------------------------------ kinematics
    def _set(self, q, hand=None):
        self.d.qpos[self.r.arm_qpos_adr] = q
        self.d.qpos[self.r.hand_qpos_adr] = self.hand_q if hand is None else hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q):
        self._set(q)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def lowest_z(self, q, hand):
        self._set(q, hand)
        m, d = self.m, self.d
        low = 10.0
        for g in self.geoms:
            R = d.geom_xmat[g].reshape(3, 3)
            p = d.geom_xpos[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                z = p[2] + (m.mesh_vert[a:a + n] @ R[2]).min()
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                z = p[2] - np.abs(R[2]) @ m.geom_size[g]
            else:
                z = p[2] - m.geom_rbound[g]
            low = min(low, z)
        return low

    def ik(self, p, R, q0, iters=15, pref=None):
        r, m, d = self.r, self.m, self.d
        q = q0.copy()
        free = ~self.stuck
        if self.stuck.any():
            q[self.stuck] = self.true_q()[self.stuck]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            self._set(q)
            Rc = d.site_xmat[self.sid].reshape(3, 3)
            ep = p - d.site_xpos[self.sid]
            er = 0.5 * sum(np.cross(Rc[:, k], R[:, k]) for k in range(3))
            e = np.r_[ep, 0.3 * er]
            if np.linalg.norm(e) < 1e-4:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.vstack([jp[:, r.arm_dof_adr], 0.3 * jr[:, r.arm_dof_adr]]) * free
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.05 * ((r.home_arm if pref is None else pref) - q) * free)
            q = np.clip(q + np.clip(dq, -0.2, 0.2) * free, self.lo, self.up)
        self._set(q)
        Rc = d.site_xmat[self.sid].reshape(3, 3)
        err = np.linalg.norm(p - d.site_xpos[self.sid]) + 0.1 * np.linalg.norm(rotvec(R @ Rc.T))
        return q, err

    def best_ik(self, p, R):
        """IK from a few seeds; returns (q, err)."""
        seeds = [self.cmd + self.delta, self.r.home_arm,
                 np.array([-0.6, -0.2, -0.1, 0.6, -1.4, 0.0, 0.0])]
        best = None
        for s in seeds:
            q, e = self.ik(p, R, s, 80)
            if best is None or e < best[1] - 1e-3:
                best = (q, e)
            if e < 0.004:
                break
        return best

    # ------------------------------------------------------------------ primitives
    def true_q(self):
        return self.obs["qpos"][:7] + self.delta

    def cube(self, color=None):
        return np.array(self.obs["blocks"][color or self.target]["pos"], dtype=float)

    def send(self, cmd=None, closure=None):
        """One control step (generator): command in reported joint space."""
        if cmd is not None:
            step = np.clip(cmd - self.cmd, -0.078, 0.078)
            self.cmd = np.clip(self.cmd + step, self.r.arm_lower - self.delta, self.r.arm_upper - self.delta)
        if closure is not None:
            self.closure = float(np.clip(closure, 0, 1))
        yield np.r_[self.cmd, self.closure]

    def wait(self, extra=1, limit=30, tol=0.015):
        for i in range(limit):
            yield from self.send()
            err = np.abs(self.obs["qpos"][:7] - self.cmd)
            err[self.stuck] = 0
            if i >= 2 and err.max() < tol and np.abs(self.obs["qvel"][:7]).max() < 0.25:
                break
        for _ in range(extra):
            yield from self.send()

    def move_joints(self, q_true, speed=0.065, closure=None):
        goal = q_true - self.delta
        n = max(1, int(np.ceil(np.abs(goal - self.cmd).max() / speed)))
        start = self.cmd.copy()
        for i in range(1, n + 1):
            yield from self.send(start + (goal - start) * i / n, closure)

    def move_line(self, p1, R1, speed=0.25, wait=True):
        p0, R0 = self.fk(self.cmd + self.delta)
        w = rotvec(R1 @ R0.T)
        n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / speed, np.linalg.norm(w) / 1.8) / 0.04)))
        # guide the path towards a good IK solution of the goal, so it stays smooth
        qs = self.cmd + self.delta
        qg, _ = self.ik(p1, R1, self.best_ik(p1, R1)[0], 30)
        n = max(n, int(np.ceil(np.abs(qg - qs).max() / 0.065)))
        q = qs
        for i in range(1, n + 1):
            s = i / n
            guide = qs + s * (qg - qs)
            seed = q + (qg - q) / (n - i + 1)
            q, err = self.ik(p0 + s * (p1 - p0), expm(s * w) @ R0, seed, 10 if i < n else 40, pref=guide)
            if err > 0.04:
                q = guide
            yield from self.send(q - self.delta)
        for _ in range(20):
            if np.abs(q - self.delta - self.cmd).max() < 1e-3:
                break
            yield from self.send(q - self.delta)
        if wait:
            yield from self.wait()

    def ramp_closure(self, c1, steps):
        c0 = self.closure
        for i in range(1, steps + 1):
            yield from self.send(closure=c0 + (c1 - c0) * i / steps)

    # ------------------------------------------------------------------ calibration
    def calibrate(self):
        """Touch the table between the bins to measure the shoulder-pitch error."""
        table = self.r.table_height
        bl, br = np.array(self.r.bin_xy["left"]), np.array(self.r.bin_xy["right"])
        spot = (bl + br) / 2
        spot = np.array([spot[0] - 0.015, spot[1]])
        R = rot_z_hand(0.0)
        high = np.r_[spot, 0.935]
        q, _ = self.best_ik(high, R)
        yield from self.move_joints(q, closure=0.25)
        yield from self.wait(extra=3)
        hq = self.obs["qpos"][7:14]
        self.limp_index = abs(hq[3] - 0.75) > 0.3
        self.limp_middle = abs(hq[5] - 0.75) > 0.3
        if self.limp_index or self.limp_middle:
            print("limp: index", self.limp_index, "middle", self.limp_middle)
        yield from self.ramp_closure(0.0, 3)
        for _ in range(20):
            if self.obs["closure"] < 0.01:
                break
            yield from self.send()
        samples = []
        for i in range(25):  # fingers lag behind: wait until the healthy ones are open
            yield from self.send()
            samples.append(self.obs["qpos"].copy())
            dev = np.abs(self.obs["qpos"][7:14] - finger_targets(0.0))
            if self.limp_index:
                dev[3:5] = 0
            if self.limp_middle:
                dev[5:7] = 0
            if i >= 7 and dev.max() < 0.002:
                break
        # sensor noise sets the contact thresholds (zero noise on a clean robot)
        noise = float(np.median(np.std(np.diff(samples[-7:], axis=0), axis=0))) / np.sqrt(2)
        fthr = max(0.004, 6 * noise)
        zthr = max(0.008, 3 * noise)

        p0, _ = self.fk(self.cmd + self.delta)
        q = self.cmd + self.delta
        z = p0[2]
        check = np.ones(7, dtype=bool)
        if self.limp_index:
            check[3:5] = False
        if self.limp_middle:
            check[5:7] = False
        fbase = np.mean(samples[-4:], axis=0)[7:14] - finger_targets(0.0)
        fbase[np.abs(fbase) > 0.02] = 0
        k = bottom = hits = 0
        found = False
        while bottom < 16 and not found:  # keep watching while late commands execute
            z = max(0.735, z - 0.07 * 0.04)
            bottom += z <= 0.735
            k += 1
            q, _ = self.ik(np.r_[spot, z], R, q, 10)
            yield from self.send(q - self.delta)
            o = self.obs
            qm = o["qpos"][:7].copy()
            fdev = np.abs(o["qpos"][7:14] - finger_targets(o["closure"]) - fbase)[check].max()
            zlag = self.fk(qm + self.delta)[0][2] - self.fk(o["arm_target"] + self.delta)[0][2]
            if k > 4 and (fdev > fthr or zlag > zthr):
                if hits == 0:
                    contact = (qm, o["qpos"][7:14].copy())
                hits += 1
                if hits >= 2:
                    # accept only if a plausible shoulder error explains the contact
                    est = self.solve_touch(*contact)
                    if est is None:
                        hits = 0
                    else:
                        found = True
            else:
                hits = 0
        if found:
            print("touch: shoulder correction deg", round(np.degrees(est), 2))
            if 0.035 < abs(est) < 0.23:
                self.delta[0] = est
        else:
            print("touch: no contact")
        # straight back up (from where the command currently is)
        p, _ = self.fk(self.cmd + self.delta)
        yield from self.move_line(np.r_[spot, max(0.93, p[2] + 0.08)], R, speed=0.3, wait=False)

    def solve_touch(self, qm, hq):
        """Shoulder-pitch correction that puts the lowest hand point on the table."""
        table = self.r.table_height
        e0 = np.eye(7)[0]
        lo, hi = -0.23, 0.23
        flo = self.lowest_z(qm + lo * e0, hq) - table
        if flo * (self.lowest_z(qm + hi * e0, hq) - table) >= 0:
            return None
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            fm = self.lowest_z(qm + mid * e0, hq) - table
            if fm * flo > 0:
                lo, flo = mid, fm
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # ------------------------------------------------------------------ task
    def grasp_options(self, p, yaw, off):
        """Choose the hand yaw (aligned with a cube face) for grasping."""
        a, b, h = off
        others = [self.cube(c)[:2] for c in COLORS if c != self.target]
        sign = 1.0 if b <= 0 else -1.0
        best = None
        # A slight twist against the cube faces (towards `sign`) grasps reliably;
        # the larger twists are alternatives for avoiding neighbours or joint limits.
        for k in (-2, -1, 0, 1, 2):
            for mis in (12, 28, 45):
                psi = yaw + k * np.pi / 2 + sign * np.radians(mis)
                if not -1.3 < psi < 1.9:
                    continue
                R = rot_z_hand(psi)
                cost = 0.3 * abs(psi - 0.25) + 0.008 * abs(mis - 12)
                site = p - R @ np.array([a, 0, b]) + [0, 0, h]
                for o in others:
                    loc = R[:2, [0, 2]].T @ (o - site[:2])
                    gap = np.linalg.norm(loc - np.clip(loc, [-0.06, -0.044], [0.11, 0.044])) - 0.03
                    cost += 40 * max(0.0, 0.025 - gap)
                if best is not None and cost >= best[0]:
                    continue
                q, e = self.best_ik(site, R)
                _, e2 = self.ik(site + [0, 0, 0.08], R, q, 60)
                cost += 100 * (e + e2)
                if best is None or cost < best[0]:
                    best = (cost, R, site)
        return best[1], best[2]

    def cube_in_hand(self):
        pos = self.cube()
        site, _ = self.fk(self.true_q())
        return pos[2] > self.r.table_height + 0.06 and np.linalg.norm(pos - site) < 0.11

    def cube_in_bin(self, side):
        pos = self.cube()
        c = np.array(self.r.bin_xy[side])
        return (np.all(np.abs(pos[:2] - c) < self.r.bin_inner_half_size)
                and pos[2] < self.r.table_height + self.r.bin_wall_height)

    def pick(self, attempt):
        # offsets: cube position in the hand (along fingers, across) and site height above cube
        b = -0.012
        if self.limp_middle and not self.limp_index:
            b = 0.012
        # (along fingers, across, height): retries probe for errors nothing else explains
        tweaks = [(0, 0, 0), (0, 0, -0.01), (0.022, 0, 0), (-0.022, 0, 0.004),
                  (0, 0.016, -0.008), (0, -0.016, -0.008), (0, 0, 0.016),
                  (0.035, 0, -0.008), (-0.035, 0, 0), (0, 0, -0.022), (0, 0.028, 0), (0, -0.028, 0)]
        da, db, dh = tweaks[attempt % len(tweaks)]
        off = (0.004 + da, b + db, 0.007 + dh)
        samples = []
        for _ in range(3):
            yield from self.send()
            samples.append(self.cube())
        p = np.mean(samples, axis=0)
        yaw = self.obs["blocks"][self.target]["yaw"]
        R, site = self.grasp_options(p, yaw, off)
        yield from self.ramp_closure(0.0, 2)
        cur, _ = self.fk(self.cmd + self.delta)
        above = site + [0, 0, 0.085]
        if cur[2] < 0.9:
            yield from self.move_line(np.r_[cur[:2], 0.93], R, speed=0.3, wait=False)
        yield from self.move_line(above, R, speed=0.35, wait=False)
        yield from self.wait(extra=0)
        yield from self.move_line(site, R, speed=0.14)
        yield from self.ramp_closure(1.0, 14)
        for _ in range(5):
            yield from self.send()
        # wait for late commands to reach the fingers
        for _ in range(12):
            if self.obs["closure"] > 0.99:
                break
            yield from self.send()
        for _ in range(3):
            yield from self.send()
        yield from self.move_line(np.r_[site[:2], 0.935], R, speed=0.25)
        return self.cube_in_hand()

    def place(self):
        r = self.r
        bin_xy = np.array(r.bin_xy[self.dest])
        _, Rm = self.fk(self.true_q())
        site, _ = self.fk(self.true_q())
        loc = Rm.T @ (self.cube() - site)
        best = None
        for psi in (-0.9, -0.5, -0.2, 0.0, 0.2, 0.4, 0.65, 0.9):
            R = rot_z_hand(psi)
            off = R @ loc
            lowp = np.r_[bin_xy, 0.822] - off
            q, e = self.best_ik(lowp, R)
            _, e2 = self.ik(lowp + [0, 0, 0.11], R, q, 80)
            cost = 100 * (e + 0.5 * e2) + 0.2 * abs(psi)
            if best is None or cost < best[0]:
                best = (cost, R)
        R = best[1]
        high = np.r_[bin_xy - (R @ loc)[:2], 0.93]
        yield from self.move_line(high, R, speed=0.35)
        # closed loop on the observed cube position
        for _ in range(2):
            if not self.cube_in_hand():
                return False
            err = bin_xy - self.cube()[:2]
            if np.linalg.norm(err) < 0.008:
                break
            high[:2] += np.clip(err, -0.1, 0.1)
            yield from self.move_line(high, R, speed=0.15)
        if not self.cube_in_hand():
            return False
        cur, _ = self.fk(self.true_q())
        low = high.copy()
        low[2] = high[2] - (self.cube()[2] - 0.818)
        yield from self.move_line(low, R, speed=0.18)
        err = bin_xy - self.cube()[:2]
        dz = 0.818 - self.cube()[2]
        if np.linalg.norm(err) > 0.012 or dz < -0.012:
            low[:2] += np.clip(err, -0.05, 0.05)
            low[2] += np.clip(dz, -0.04, 0.02)
            yield from self.move_line(low, R, speed=0.08)
        # let go and go straight up
        yield from self.ramp_closure(0.0, 10)
        for _ in range(4):
            yield from self.send()
        for _ in range(12):
            if self.obs["closure"] < 0.05:
                break
            yield from self.send()
        yield from self.move_line(np.r_[low[:2], 0.93], R, speed=0.2)
        for _ in range(22):
            yield from self.send()
        return self.cube_in_bin(self.dest)

    def script(self):
        yield from self.calibrate()
        attempt = 0
        while True:
            if not self.cube_in_bin(self.dest):
                ok = yield from self.pick(attempt)
                print("t=%.1f pick %d ok=%s cube=%s" % (self.obs["t"], attempt, ok, self.cube().round(3)))
                if not ok:
                    attempt += 1
                    continue
                ok = yield from self.place()
                print("t=%.1f place ok=%s cube=%s" % (self.obs["t"], ok, self.cube().round(3)))
                if not ok:
                    attempt += 1
            else:
                yield from self.send(closure=0.0)

    def act(self, obs):
        self.obs = obs
        self.hand_q = np.array(obs["qpos"][7:14], dtype=float)
        if self.gen is None:
            self.cmd = np.array(obs["arm_target"], dtype=float)
            self.closure = float(obs["closure"])
            self.q_start = np.array(obs["qpos"][:7], dtype=float)
            self.target_start = self.cmd.copy()
            self.gen = self.script()
        # a joint that stays put although its executed target moved far away is stuck
        bad = ((np.abs(obs["arm_target"] - self.target_start) > 0.3)
               & (np.abs(obs["qpos"][:7] - self.q_start) < 0.02))
        if bad.any() and not (bad <= self.stuck).all():
            self.stuck |= bad
            print("stuck joint", np.where(bad)[0])
        return next(self.gen)
