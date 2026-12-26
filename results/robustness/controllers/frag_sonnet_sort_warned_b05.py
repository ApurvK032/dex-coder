import numpy as np
import mujoco

E8 = np.deg2rad(8.0)
CUBE_HALF = 0.025


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def palm_down(psi, tilt=0.0):
    """Site frame: x along fingers (heading psi), y out of palm (down), z = x cross y.
    tilt > 0 pitches the fingers downward."""
    x = np.array([np.cos(psi) * np.cos(tilt), np.sin(psi) * np.cos(tilt), -np.sin(tilt)])
    y = np.array([-np.cos(psi) * np.sin(tilt), -np.sin(psi) * np.sin(tilt), -np.cos(tilt)])
    return np.column_stack([x, y, np.cross(x, y)])


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        m = robot.model
        self.m = m
        self.d = mujoco.MjData(m)
        self.sid = m.site(robot.grasp_site).id
        self.adr = np.array(robot.arm_qpos_adr)
        self.dof = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower) + 0.01
        self.hi = np.array(robot.arm_upper) - 0.01
        self.home = np.array(robot.home_arm, float)
        self.hi[1] = -0.1  # keep the elbow away from the torso
        self.body_geom = np.zeros((2, m.ngeom), bool)  # [arm geoms, trunk geoms]
        for g in range(m.ngeom):
            b = m.body(m.geom_bodyid[g]).name
            self.body_geom[0, g] = b.startswith(("right_shoulder", "right_elbow", "right_wrist", "right_hand"))
            self.body_geom[1, g] = b == "torso_link" or b == "pelvis" or ("hip" in b)
        self.dt = robot.control_dt
        self.target = task["target"]
        self.bin = np.array(robot.bin_xy[task["destination"]], float)
        self.table = robot.table_height
        # hand collision vertices (for contact-height calibration)
        self.hand_geoms = []
        for g in range(m.ngeom):
            b = m.body(m.geom_bodyid[g]).name
            if ("right_hand" in b or "right_wrist" in b) and m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].copy()
                self.hand_geoms.append((g, v))
        self.err = np.zeros(7)  # joint sensor errors (reading - truth)
        self.limp = set()
        self.obs = None
        self.clos = 0.0
        self.cmd = None         # last commanded arm target (sensor frame)
        self.qd = None          # desired true joint angles
        self.corr = np.zeros(7)  # integral correction of tracking error
        self.gen = None
        self.cube_est = {}

    # ------------------------------------------------------------ kinematics
    def fk(self, q, hand=None):
        d = self.d
        d.qpos[self.adr] = q
        if hand is not None:
            d.qpos[self.r.hand_qpos_adr] = hand
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def jac(self):
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
        return jp[:, self.dof], jr[:, self.dof]

    def ik(self, p, R, q0, iters=60, null=0.15):
        q = np.clip(q0, self.lo, self.hi).copy()
        W = 0.3
        for it in range(iters):
            pc, Rc = self.fk(q)
            ep = p - pc
            er = rotvec(R @ Rc.T)
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3 and it > 3:
                break
            Jp, Jr = self.jac()
            J = np.vstack([Jp, W * Jr])
            e = np.concatenate([ep, W * er])
            A = J @ J.T + 1e-4 * np.eye(6)
            dq = J.T @ np.linalg.solve(A, e)
            N = np.eye(7) - J.T @ np.linalg.solve(A, J)
            dq += N @ (null * (self.home - q)) * 0.3
            n = np.max(np.abs(dq))
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, self.lo, self.hi)
        pc, Rc = self.fk(q)
        return q, np.linalg.norm(p - pc), np.linalg.norm(rotvec(R @ Rc.T))

    def self_collision(self, q):
        """Penetration depth between the right arm and the robot's trunk at pose q."""
        d = self.d
        d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        mujoco.mj_collision(self.m, d)
        worst = 0.0
        arm, trunk = self.body_geom
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = c.geom1, c.geom2
            if (arm[a] and trunk[b]) or (arm[b] and trunk[a]):
                worst = max(worst, -c.dist)
        return worst

    def best_ik(self, p, R, q_ref):
        rng = np.random.default_rng(1)
        best = None
        seeds = [q_ref, self.home, np.array([-0.3, -0.3, 0, 0.6, 0, 0, 0.0])]
        seeds += [np.clip(self.home + rng.normal(0, 0.7, 7), self.lo, self.hi) for _ in range(3)]
        for s in seeds:
            q, ep, er = self.ik(p, R, s, iters=100)
            margin = np.min(np.minimum(q - self.lo, self.hi - q))
            cost = ep * 100 + er * 3 + 0.08 * np.linalg.norm(q - q_ref) + max(0, 0.15 - margin) * 0.5
            cost += self.self_collision(q) * 300
            if best is None or cost < best[0]:
                best = (cost, q, ep, er)
        return best

    def true_q(self):
        return np.array(self.obs["qpos"][:7], float) - self.err

    def true_site(self):
        return self.fk(self.true_q(), self.obs["qpos"][7:])

    def lowest_z(self, q, hand):
        self.fk(q, hand)
        zs = []
        for g, v in self.hand_geoms:
            R = self.d.geom_xmat[g].reshape(3, 3)
            zs.append((v @ R[2]).min() + self.d.geom_xpos[g][2])
        return min(zs)

    def cube(self, name=None):
        return np.array(self.obs["blocks"][name or self.target]["pos"], float)

    def filter_cubes(self, obs):
        """Average out measurement noise on cubes that are not moving."""
        for k, b in obs["blocks"].items():
            p = np.array(b["pos"], float)
            yaw = float(b["yaw"])
            old = self.cube_est.get(k)
            if old is not None and np.linalg.norm(p - old[0]) < 0.01:
                dy = (yaw - old[1] + np.pi / 4) % (np.pi / 2) - np.pi / 4
                p = old[0] + 0.3 * (p - old[0])
                yaw = old[1] + 0.3 * dy
            self.cube_est[k] = (p, yaw)
            obs["blocks"][k] = dict(b, pos=p, yaw=yaw)

    # ------------------------------------------------------------ primitives
    def send(self):
        """Yield one action for the current desired true pose."""
        goal = self.qd + self.corr + self.err
        goal = np.clip(goal, self.r.arm_lower, self.r.arm_upper)
        self.cmd = self.cmd + np.clip(goal - self.cmd, -0.079, 0.079)
        yield np.concatenate([self.cmd, [self.clos]])

    def wait(self, sec):
        for _ in range(int(round(sec / self.dt))):
            yield from self.send()

    def settle(self, tmax=2.0, fix=True, tol=0.009):
        """Wait until the (possibly delayed) command has been executed and the arm is still."""
        n = int(tmax / self.dt)
        ok = 0
        fixes = 0
        for _ in range(n):
            yield from self.send()
            o = self.obs
            arrived = np.max(np.abs(o["arm_target"] - self.cmd)) < 2e-3
            still = np.max(np.abs(o["qvel"][:7])) < 0.08
            ok = ok + 1 if (arrived and still) else 0
            if ok >= 2:
                e = self.qd - self.true_q()
                if fix and fixes < 3 and np.max(np.abs(e)) > tol:
                    self.corr = np.clip(self.corr + e, -0.25, 0.25)
                    fixes += 1
                    ok = 0
                    continue
                return

    def move_joint(self, q_goal, speed=1.2):
        q0 = self.qd.copy()
        T = max(np.max(np.abs(q_goal - q0)) / speed, 0.2)
        n = int(np.ceil(T / self.dt))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s) * 0.5 + s * 0.5
            self.qd = q0 + s * (q_goal - q0)
            yield from self.send()

    def move_line(self, p, R, speed=0.15, ang=1.5):
        """Straight-line motion of the grasp site, from the current desired pose."""
        p0, R0 = self.fk(self.qd)
        rv = rotvec(R @ R0.T)
        T = max(np.linalg.norm(p - p0) / speed, np.linalg.norm(rv) / ang, 0.12)
        n = int(np.ceil(T / self.dt))
        q = self.qd.copy()
        path = []
        for i in range(1, n + 1):
            s = i / n
            a = np.linalg.norm(rv)
            if a > 1e-6:
                quat = np.zeros(4)
                mujoco.mju_axisAngle2Quat(quat, rv / a, a * s)
                M = np.zeros(9)
                mujoco.mju_quat2Mat(M, quat)
                Ri = M.reshape(3, 3) @ R0
            else:
                Ri = R
            q, _, _ = self.ik(p0 + s * (p - p0), Ri, q, iters=12, null=0.02)
            path.append(q)
        yield from self.follow(path)

    def follow(self, path):
        """Stream joint waypoints, stretching time where joints would exceed their speed."""
        prev = self.qd.copy()
        for q in path:
            k = max(1, int(np.ceil(np.max(np.abs(q - prev)) / 0.065)))
            for j in range(1, k + 1):
                self.qd = prev + (q - prev) * j / k
                yield from self.send()
            prev = q

    def glide(self, q1, speed=1.2):
        """Joint-space move to q1 during which the grasp site is never allowed to sag."""
        q0 = self.qd.copy()
        z0 = self.fk(q0)[0][2]
        z1 = self.fk(q1)[0][2]
        zmin = min(self.table + 0.15, z1)
        n = max(int(np.ceil(np.max(np.abs(q1 - q0)) / (speed * self.dt))), 6)
        path = []
        for i in range(1, n + 1):
            s = i / n
            qs = q0 + s * (q1 - q0)
            p, R = self.fk(qs)
            floor = min(zmin, z0 + 0.4 * s)
            if p[2] < floor:
                qs = self.ik(np.array([p[0], p[1], floor]), R, qs, iters=15, null=0.0)[0]
            path.append(qs)
        yield from self.follow(path)

    # ------------------------------------------------------------ calibration
    def check_fingers(self, hand_hist):
        h = np.array(hand_hist)
        if len(h) == 0:
            return
        rng = h.max(0) - h.min(0)
        for name, idx in (("index", [3, 4]), ("middle", [5, 6]), ("thumb", [1, 2])):
            if max(rng[idx]) < 0.15:
                self.limp.add(name)

    def probe_spot(self):
        """Pick a free table point for the fingertip-touch calibration."""
        blocks = [np.array(b["pos"][:2]) for b in self.obs["blocks"].values()]
        shoulder = np.array([0.0, 1.085])
        best = None
        for x in (0.29, 0.30, 0.31, 0.32):
            for y in (-0.18, -0.16, -0.20, -0.14, -0.22, -0.25, -0.30, -0.10, -0.35, -0.06):
                clear = 1.0
                for e in (-E8, 0, E8):
                    # where the thumb tip really goes if the sensor error is e
                    rx, rz = x - shoulder[0], self.table - shoulder[1]
                    xt = rx * np.cos(e) - rz * np.sin(e)
                    pt = np.array([xt, y])
                    for b in blocks:
                        clear = min(clear, np.max(np.abs(pt - b)) - 0.055)
                    for bn in self.r.bin_xy.values():
                        # the hand must not come down on a bin wall
                        clear = min(clear, max(bn[0] - 0.085 - xt, abs(y - bn[1]) - 0.092))
                score = min(clear, 0.03) - 0.05 * abs(y + 0.18) - 0.05 * abs(x - 0.31)
                if best is None or score > best[0]:
                    best = (score, x, y)
        return best[1], best[2]

    def calibrate(self):
        hist = []
        x, y = self.probe_spot()
        R = palm_down(0.0)
        # thumb tip sits about 0.047 behind and 0.028 below the grasp site
        p_hi = np.array([x + 0.047, y, self.table + 0.028 + 0.12])
        sol = self.best_ik(p_hi, R, self.home)
        self.clos = 1.0
        # travel high (the hand may really be 5 cm lower than believed) while
        # exercising the fingers to find dead ones
        q_via = self.ik(p_hi + np.array([0, 0, 0.035]), R, sol[1], iters=80)[0]

        def approach():
            yield from self.glide(q_via, speed=1.3)
            while len(hist) < 30:
                yield from self.send()

        for action in approach():
            if len(hist) >= 24:
                self.clos = 0.0
                action[7] = 0.0
            yield action
            hist.append(np.array(self.obs["qpos"][7:]))
        self.check_fingers(hist)
        self.clos = 0.0
        yield from self.move_line(p_hi, R, speed=0.2)
        yield from self.settle(2.0)
        # make sure the hand has reopened
        for _ in range(20):
            h = self.obs["qpos"][7:]
            if abs(h[2]) < 0.05 and (abs(h[3]) < 0.1 or "index" in self.limp):
                break
            yield from self.send()

        # descend until the arm feels the table
        kp = np.array([self.m.actuator(j).gainprm[0] for j in self.r.arm_joints])
        kd = np.array([-self.m.actuator(j).biasprm[2] for j in self.r.arm_joints])
        p = p_hi.copy()
        q = self.qd.copy()
        base = []
        recent = []
        hits = 0
        contact = None
        cubes0 = {k: np.array(v["pos"]) for k, v in self.obs["blocks"].items()}
        low_nominal = self.table + 0.028 - 0.075
        k = 0
        while p[2] > low_nominal:
            k += 1
            speed = 0.045
            p[2] -= speed * self.dt
            q, _, _ = self.ik(p, R, q, iters=12, null=0.0)
            self.qd = q
            yield from self.send()
            o = self.obs
            res = kp * (o["arm_target"] - o["qpos"][:7]) - kd * o["qvel"][:7]
            self.fk(self.true_q())
            Jz = self.jac()[0][2]
            moving = np.max(np.abs(o["arm_target"] - self.hold_start)) > 1e-3
            F = -float(Jz @ res) / float(Jz @ Jz)
            if not moving:
                continue
            if len(base) < 10:
                base.append(F)
                continue
            recent.append((F, np.array(o["qpos"], float)))
            recent = recent[-3:]
            dF = float(np.mean([f for f, _ in recent])) - float(np.median(base))
            moved = any(np.linalg.norm(np.array(v["pos"]) - cubes0[kk]) > 0.014 for kk, v in o["blocks"].items())
            # threshold grows with sensor noise; the arm is stiff, so a few
            # newtons more cost only a millimetre of extra travel
            limit = max(5.0, 3.5 * float(np.std(base)))
            if (len(recent) == 3 and dF > limit) or moved:
                hits += 1
                if hits >= 2 or moved:
                    # the arm rests against the obstacle: average the last readings
                    mean = np.mean([x for _, x in recent[-2:]], axis=0)
                    contact = (mean[:7], mean[7:], moved)
                    break
            else:
                hits = 0
        if contact is None:
            return
        qs, hand, moved = contact  # sensed angles at contact

        def solve(h_contact, joint):
            """Sensor error on `joint` that puts the lowest hand point at h_contact."""
            axis = np.eye(7)[joint]
            lo, hi = -0.3, 0.3
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                z = self.lowest_z(qs - mid * axis, hand)
                z2 = self.lowest_z(qs - (mid + 0.01) * axis, hand)
                if (z - h_contact) * (1 if z2 > z else -1) > 0:
                    hi = mid
                else:
                    lo = mid
            return 0.5 * (lo + hi)

        def off_known(x):
            return min(abs(x - h) for h in (-E8, 0.0, E8))

        top = self.table + 2 * CUBE_HALF  # cube top / bin rim
        surface = top if moved else self.table
        joint = 0
        raw = solve(surface, 0)
        if off_known(raw) > 0.028:
            other = solve(self.table if moved else top, 0)
            elbow = solve(surface, 3)
            if off_known(other) < 0.015:
                raw = other
            elif off_known(elbow) < 0.02:  # not the shoulder: an elbow sensor explains it
                joint, raw = 3, elbow
        est = raw
        # snap to the known fault sizes when close
        for h in (-E8, 0.0, E8):
            if abs(est - h) < 0.035:
                est = h
        if abs(est) > 0.2:
            est = E8 * np.sign(est)
        print("calib est deg", np.rad2deg(raw).round(2), "used", np.rad2deg(est).round(2),
              "limp", self.limp, "moved", moved, "t", round(self.obs["t"], 2))
        self.err[joint] = est
        true_contact = qs - self.err
        self.corr[:] = 0
        # go straight back up from the real contact pose
        pc, Rc = self.fk(true_contact)
        self.qd = self.cmd - self.err
        pn, Rn = self.fk(self.qd)
        yield from self.move_line(np.array([pn[0], pn[1], max(pn[2], pc[2]) + 0.09]), R, speed=0.2)

    # ------------------------------------------------------------ pick and place
    def grasp_pose(self, variant):
        obs_b = self.obs["blocks"][self.target]
        c = self.cube()
        yaw = obs_b["yaw"]
        cands = []
        for k in range(-4, 5):
            psi = yaw + k * np.pi / 2
            if -1.0 < psi < 1.5:
                cands.append(psi)
        best = None
        for psi in cands:
            R = palm_down(psi)
            sol = self.best_ik(self.grasp_point(c, R, variant), R, self.qd)
            cost = sol[0] + 0.1 * abs(psi - 0.2)
            if best is None or cost < best[0]:
                best = (cost, psi, R, sol)
        return best[2], best[3]

    def grasp_point(self, c, R, variant):
        dx, dz, lat = variant
        if "index" in self.limp:
            lat += 0.013
        if "middle" in self.limp:
            lat -= 0.013
        return c + np.array([0, 0, 0.020 + dz]) + R[:, 0] * dx + R[:, 2] * lat

    def in_bin(self):
        c = self.cube()
        return np.all(np.abs(c[:2] - self.bin) < self.r.bin_inner_half_size) and c[2] < self.table + 0.05

    def script(self):
        self.hold_start = np.array(self.obs["arm_target"], float)
        yield from self.calibrate()
        # (along fingers, height, sideways) offsets; the later ones are large to
        # cope with a hand that is a few cm away from where the sensors put it
        variants = [(0, 0, 0), (0, -0.008, 0), (0.03, 0, 0), (-0.03, 0, 0),
                    (0, -0.004, 0.022), (0, -0.004, -0.022), (0.045, 0, 0), (-0.045, 0, 0),
                    (0.012, 0.01, 0)]
        vi = 0
        fails = 0
        err0 = self.err[0]
        while True:
            if self.in_bin():
                self.clos = 0.0
                yield from self.wait(1.0)
                continue
            variant = variants[vi % len(variants)]
            ok = yield from self.pick(variant)
            if ok:
                ok = yield from self.place()
            if not ok:
                print("attempt failed t", round(self.obs["t"], 2), "variant", variant, "cube", self.cube().round(3))
                vi += 1
                fails += 1
                if fails == 3:
                    self.err[0] = err0 + (E8 if err0 <= 0.02 else -E8)
                    vi = 0
                elif fails == 5:
                    self.err[0] = err0 - (E8 if err0 >= -0.02 else -E8)
                    vi = 0
                elif fails == 7:
                    self.err[0] = err0

    def pick(self, variant):
        self.clos = 0.0
        self.corr[:] = 0
        c = self.cube()
        if c[2] < self.table - 0.02:
            yield from self.wait(1.0)
            return False
        R, sol = self.grasp_pose(variant)
        grasp = self.grasp_point(c, R, variant)
        above = grasp + np.array([0, 0, 0.09])
        pc, Rc = self.fk(self.qd)
        if pc[2] < above[2] - 0.02:
            yield from self.move_line(np.array([pc[0], pc[1], above[2]]), Rc, speed=0.25)
        yield from self.glide(self.ik(above, R, sol[1], iters=80)[0], speed=1.4)
        yield from self.settle(1.5)
        # the cube may have moved meanwhile
        c = self.cube()
        grasp = self.grasp_point(c, R, variant)
        yield from self.move_line(grasp, R, speed=0.13)
        yield from self.settle(1.5)
        # close: fingers first, then the thumb
        for i in range(1, 21):
            self.clos = i / 20
            yield from self.send()
        for _ in range(25):
            yield from self.send()
            if self.obs["closure"] > 0.95 and np.max(np.abs(self.obs["qvel"][7:])) < 0.15:
                break
        yield from self.wait(0.16)
        z0 = self.cube()[2]
        p0, _ = self.fk(self.qd)
        yield from self.move_line(np.array([p0[0], p0[1], self.table + 0.16]), R, speed=0.2)
        yield from self.settle(1.0, fix=False)
        ps, _ = self.true_site()
        if self.cube()[2] < z0 + 0.05 or np.linalg.norm(self.cube() - ps) > 0.09:
            self.clos = 0.0
            yield from self.wait(0.6)
            p0, R0 = self.fk(self.qd)
            yield from self.move_line(p0 + np.array([0, 0, 0.03]), R0, speed=0.15)
            yield from self.settle(1.0, fix=False)
            return False
        return True

    def holding(self):
        ps, _ = self.true_site()
        return np.linalg.norm(self.cube() - ps) < 0.08 and self.cube()[2] > self.table + 0.04

    def place(self):
        ps, Rs = self.true_site()
        offset = Rs.T @ (self.cube() - ps)  # cube in the hand frame
        high = self.table + 0.155
        low = self.table + 0.090
        Rh = self.fk(self.qd)[1]
        cur = np.arctan2(Rh[1, 0], Rh[0, 0])
        best = None
        for psi in (cur, cur - 0.4, cur + 0.4, 0.1, 0.6, 1.1):
            R = palm_down(psi)
            p = np.r_[self.bin, high] - R @ offset
            sol = self.best_ik(p, R, self.qd)
            sol2 = self.ik(np.r_[self.bin, low] - R @ offset, R, sol[1], iters=80)
            cost = sol2[1] * 100 + sol2[2] * 3 + sol[2] * 100 + sol[3] * 3 + 0.3 * abs(psi - cur)
            if best is None or cost < best[0]:
                best = (cost, R, p, sol[1])
        _, R, p, q = best
        # carry at a safe height
        yield from self.glide(q, speed=1.0)
        yield from self.settle(1.5)
        if not self.holding():
            return False
        # visual servo on the cube above the bin, then lower
        _, Rn = self.fk(self.qd)
        for height, tol, iters in ((high, 0.02, 1), (low, 0.012, 3)):
            for i in range(iters + 1):
                ps, Rs = self.true_site()
                c = self.cube()
                goal = np.r_[self.bin, height]
                if i > 0 or height == high:
                    delta = goal - c
                    if np.linalg.norm(delta[:2]) < tol and abs(delta[2]) < 0.012:
                        break
                pd, _ = self.fk(self.qd)
                # move the hand by the cube's remaining error
                yield from self.move_line(pd + (goal - c), Rn, speed=0.14)
                yield from self.settle(1.2, fix=False)
                if not self.holding() and not self.in_bin():
                    return False
        # release
        self.clos = 0.0
        yield from self.wait(0.5)
        for _ in range(20):
            yield from self.send()
            if self.obs["closure"] < 0.05 and np.max(np.abs(self.obs["qvel"][7:])) < 0.2:
                break
        yield from self.wait(0.16)
        pd, _ = self.fk(self.qd)
        yield from self.move_line(pd + np.array([0, 0, 0.09]), Rn, speed=0.15)
        yield from self.settle(1.0, fix=False)
        yield from self.wait(0.4)
        return self.in_bin()

    def act(self, obs):
        obs = dict(obs, blocks=dict(obs["blocks"]))
        self.filter_cubes(obs)
        self.obs = obs
        if self.gen is None:
            self.cmd = np.array(obs["arm_target"], float)
            # the episode starts at the home pose: a reading that differs is a sensor error
            diff = np.array(obs["qpos"][:7], float) - self.home
            self.err = np.where(np.abs(diff) > 0.06, diff, 0.0)
            self.qd = np.array(obs["qpos"][:7], float) - self.err
            self.gen = self.script()
        return next(self.gen)
