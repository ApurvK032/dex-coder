
import numpy as np
import mujoco

TABLE_Z = 0.78


def Rdes(psi):
    """Palm-down hand orientation: x = fingers direction (heading psi), y = down."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


class Controller:
    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.home = np.array(robot.home_arm)
        self.q_ref = self.home.copy()
        self.q_ref[1:4] = [-1.0, -0.4, 0.2]   # elbow out, clear of the torso
        self.adr = np.array(robot.arm_qpos_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.dt = robot.control_dt
        self.err = 0.0          # shoulder pitch: reported = true + err
        self.cmd = self.home.copy()   # commanded target (reported frame)
        self.closure = 0.0
        self.delay = 0          # action delay in control steps
        self.limp = set()
        self.obs = None
        self.psi = 0.0
        self._collect_hand_points()
        self.gx, self.gz = 0.001, 0.001   # grasp offsets (x back from cube, height above it)
        self.regrasps = 0
        self.failed = []                  # hand headings that did not work
        self.estimate = 0.0               # shoulder offset found by touching
        self.misses = 0
        self.plan = self._run()

    # ------------------------------------------------------------------ kinematics
    def _collect_hand_points(self):
        m = self.m
        self.hand_pts = []
        for g in range(m.ngeom):
            name = m.body(int(m.geom_bodyid[g])).name
            if not (name.startswith("right_hand") or name.startswith("right_wrist")):
                continue
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                V = np.array(m.mesh_vert[a:a + n], dtype=float)
            else:
                s = m.geom_size[g]
                V = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * s
            self.hand_pts.append((g, V))

    def fk(self, q):
        d = self.d
        d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def clearance(self, q_true, hand_q):
        """Height of the lowest hand point above whatever is under it (table or a cube top)."""
        self.d.qpos[self.hadr] = hand_q
        self.fk(q_true)
        pts = []
        for g, V in self.hand_pts:
            R = self.d.geom_xmat[g].reshape(3, 3)
            pts.append(V @ R.T + self.d.geom_xpos[g])
        W = np.vstack(pts)
        W = W[W[:, 0] > 0.14]              # only points above the table top count
        if len(W) == 0:
            return 10.0
        surf = np.full(len(W), TABLE_Z)
        for c in ("red", "green", "blue"):
            p, a = self.block(c), self.yaw(c)
            dx, dy = W[:, 0] - p[0], W[:, 1] - p[1]
            u = dx * np.cos(a) + dy * np.sin(a)
            v = -dx * np.sin(a) + dy * np.cos(a)
            inside = (np.abs(u) < 0.026) & (np.abs(v) < 0.026)
            surf[inside] = p[2] + 0.025
        return float((W[:, 2] - surf).min())

    def ik(self, p, R, q0, iters=100):
        """Damped least squares on the TRUE joint angles."""
        q = np.clip(q0, self.lo, self.hi).copy()
        m, d = self.m, self.d
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        w = 0.25
        for it in range(iters):
            cp, cR = self.fk(q)
            er = 0.5 * sum(np.cross(cR[:, k], R[:, k]) for k in range(3))
            e = np.r_[p - cp, er * w]
            if it >= 3 and np.linalg.norm(e) < 3e-4:   # a few steps also pull to q_ref
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dadr], jr[:, self.dadr] * w])
            Ji = J.T @ np.linalg.inv(J @ J.T + 2e-5 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.06 * (self.q_ref - q))
            n = np.abs(dq).max()
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q

    def ik_error(self, p, R, q):
        cp, cR = self.fk(q)
        er = 0.5 * sum(np.cross(cR[:, k], R[:, k]) for k in range(3))
        return np.linalg.norm(p - cp) + 0.15 * np.linalg.norm(er)

    def collides_body(self, q_true):
        d = self.d
        d.qpos[self.adr] = q_true
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        mujoco.mj_collision(self.m, d)
        for c in d.contact[:d.ncon]:
            n1 = self.m.body(int(self.m.geom_bodyid[c.geom1])).name
            n2 = self.m.body(int(self.m.geom_bodyid[c.geom2])).name
            pair = n1 + " " + n2
            if ("torso" in pair or "pelvis" in pair) and "right" in pair:
                return True
        return False

    def offset(self):
        o = np.zeros(7)
        o[0] = self.err
        return o

    def q_meas_true(self):
        return np.array(self.obs["qpos"][:7]) - self.offset()

    def q_cmd_true(self):
        return self.cmd - self.offset()

    def cur_pose(self):
        """Commanded hand position and heading (true frame)."""
        p, R = self.fk(self.q_cmd_true())
        return p, float(np.arctan2(R[1, 0], R[0, 0]))

    # ------------------------------------------------------------------ motion primitives
    def act(self, obs):
        self.obs = obs
        try:
            next(self.plan)
        except StopIteration:
            pass
        return [float(v) for v in self.cmd] + [float(self.closure)]

    def set_true(self, q):
        t = np.clip(q + self.offset(), self.lo, self.hi)
        self.cmd = self.cmd + np.clip(t - self.cmd, -0.075, 0.075)

    def settled(self, tol=0.02):
        o = self.obs
        return (np.abs(np.array(o["arm_target"]) - self.cmd).max() < 2e-3
                and np.abs(np.array(o["qpos"][:7]) - self.cmd).max() < tol)

    def wait(self, seconds):
        for _ in range(int(round(seconds / self.dt))):
            yield

    def wait_settled(self, max_s=1.0, tol=0.012):
        for _ in range(int(max_s / self.dt) + self.delay):
            yield
            if self.settled(tol):
                return

    def move_line(self, p1, psi1, speed=0.15):
        """Straight hand path with the palm down, turning to heading psi1."""
        p0, psi0 = self.cur_pose()
        dpsi = (psi1 - psi0 + np.pi) % (2 * np.pi) - np.pi
        T = max(np.linalg.norm(p1 - p0) / speed, abs(dpsi) / 1.6, 0.08)
        n = max(2, int(np.ceil(1.15 * T / self.dt)))
        q = self.q_cmd_true()
        for i in range(1, n + 1):
            s = i / n
            s = 0.5 * s + 0.5 * s * s * (3 - 2 * s)
            p = p0 + (p1 - p0) * s
            q = self.ik(p, Rdes(psi0 + dpsi * s), q, 40)
            self.set_true(q)
            yield
        for _ in range(12):
            if np.abs(np.clip(q + self.offset(), self.lo, self.hi) - self.cmd).max() < 2e-3:
                break
            q = self.ik(p1, Rdes(psi1), q, 40)
            self.set_true(q)
            yield

    def travel(self, p1, psi1, speed=0.28, height=0.905):
        """Lift to a safe height, then move across."""
        p0, psi0 = self.cur_pose()
        if p0[2] < height - 0.02 and np.linalg.norm(p1[:2] - p0[:2]) > 0.02:
            yield from self.move_line(np.array([p0[0], p0[1], height]), psi0, speed=0.15)
        yield from self.move_line(p1, psi1, speed=speed)

    # ------------------------------------------------------------------ helpers
    def block(self, color):
        return np.array(self.obs["blocks"][color]["pos"], dtype=float)

    def yaw(self, color):
        return float(self.obs["blocks"][color]["yaw"])

    def others(self, *excl):
        return [self.block(c) for c in ("red", "green", "blue") if c not in excl]

    def choose_psi(self, center, yaw_block, obstacles, z_lo, z_hi):
        """Pick a hand heading aligned with a cube face."""
        best = None
        for k in range(-4, 5):
            psi = yaw_block + k * np.pi / 2
            psi = (psi + np.pi) % (2 * np.pi) - np.pi
            if psi < -1.75 or psi > 1.75:
                continue
            R = Rdes(psi)
            cost = 0.0
            q = self.q_ref
            for z in (z_lo, z_hi):
                p = np.array([center[0], center[1], z])
                q = self.ik(p, R, q, 150)
                cost += 100 * self.ik_error(p, R, q)
                margin = np.min(np.r_[q - self.lo, self.hi - q])
                cost += max(0.0, 0.25 - margin)
                if self.collides_body(q):
                    cost += 3.0
            for ob in obstacles:
                r = ob - center
                if abs(ob[2] - center[2]) > 0.04 and ob[2] < center[2]:
                    continue
                lx, lz = r @ R[:, 0], r @ R[:, 2]
                # fingers sweep on +x, thumb lives on -x
                if -0.11 < lx < -0.02 and abs(lz) < 0.065:
                    cost += 3.0 * (1.0 - abs(lz) / 0.09)
                if 0.02 < lx < 0.13 and abs(lz) < 0.085:
                    cost += 3.0 * (1.0 - abs(lz) / 0.11) * min(1.0, (0.13 - lx) / 0.04)
            cost += 0.25 * abs(psi - 0.1)
            # curling fingers must not land on a bin wall
            tip = center[:2] + 0.07 * R[:2, 0]
            for bx, by in self.robot.bin_xy.values():
                if abs(tip[0] - bx) < 0.07 and abs(tip[1] - by) < 0.075:
                    cost += 1.5
            cost += 0.8 * sum(abs(psi - f) < 0.3 for f in self.failed)
            if best is None or cost < best[0]:
                best = (cost, psi)
        return best[1]

    # ------------------------------------------------------------------ fault detection
    def probe_hand(self):
        """Flex the fingers briefly: finds the action delay and limp fingers."""
        self.closure = 0.3
        n = 0
        seen = None
        while n < 30:
            yield
            n += 1
            if seen is None and self.obs["closure"] > 0.29:
                seen = n
            if seen is not None and n >= seen + 7:
                break
        self.delay = max(0, (seen or 1) - 1)
        h = np.array(self.obs["qpos"][7:14])
        if h[3] + h[4] < 0.3:
            self.limp.add("index")
        if h[5] + h[6] < 0.3:
            self.limp.add("middle")
        print("delay steps", self.delay, "limp", self.limp, "hand q", np.round(h, 2))
        self.closure = 0.0

    def touch_spot(self):
        cubes = self.others()
        best = None
        tc = self.block(self.task["target"])
        R = Rdes(0.1)
        for x in (0.235, 0.255, 0.275, 0.295, 0.31):      # thumb stays well on the table
            for y in (-0.39, -0.36, -0.33, -0.30, -0.27, -0.24, -0.21, -0.18, -0.15, -0.12, -0.09):
                if y < -0.35 and x > 0.25:
                    continue
                p = np.array([x, y, 0.81])
                tip = p[:2] - 0.047 * R[:2, 0]
                # the thumb tip may be off by several cm along x if the shoulder reads wrong
                clear = min(np.hypot(max(0.0, abs(c[0] - tip[0]) - 0.045), c[1] - tip[1])
                            for c in cubes)
                score = min(clear, 0.08) - 0.07 * np.linalg.norm(p[:2] - tc[:2])
                if clear < 0.062:
                    score -= 1.0          # would brush a cube on the way down
                if best is None or score > best[0]:
                    cand = True
                    q = self.q_ref
                    for z in (0.91, 0.765):
                        pz = np.array([x, y, z])
                        q = self.ik(pz, R, q, 150)
                        if self.ik_error(pz, R, q) > 0.005 or self.collides_body(q):
                            cand = False
                            break
                    if cand:
                        best = (score, p)
        if best is None:
            return np.array([0.24, -0.34, 0.81])
        return best[1]

    def calibrate(self):
        """Lower the hand until it touches the table, then solve for the shoulder offset."""
        spot = self.touch_spot()
        top = np.array([spot[0], spot[1], 0.91])
        mover = self.move_line(top, 0.1, speed=0.3)
        probe = self.probe_hand()
        a = b = True
        while a or b:
            if b:
                b = next(probe, False) is not False
            if a:
                a = next(mover, False) is not False
            yield
        yield from self.wait_settled(1.2, 0.006)

        speed = 0.05 if self.delay < 3 else 0.035
        R = Rdes(0.1)
        q = self.q_cmd_true()
        start = self.cur_pose()[0]
        z = start[2]
        gaps = []
        contact = False
        while z > 0.735:
            z -= speed * self.dt
            q = self.ik(np.array([spot[0], spot[1], z]), R, q, 30)
            self.set_true(q)
            yield
            o = self.obs
            pm, _ = self.fk(np.array(o["qpos"][:7]))
            pt, _ = self.fk(np.array(o["arm_target"]))
            gap = pm[2] - pt[2]
            moved = start[2] - self.fk(np.array(o["arm_target"]) - self.offset())[0][2]
            if moved > 0.004:
                gaps.append(gap)
            if len(gaps) >= 14:
                base = np.median(gaps[-13:-6])      # recent free-motion lag
                if gaps[-1] - base > 0.0035 and gaps[-2] - base > 0.0022:
                    contact = True
                    break
        if contact:
            qm = np.array(self.obs["qpos"][:7])
            hq = np.array(self.obs["qpos"][7:14])

            def f(e):
                qq = qm.copy()
                qq[0] -= e
                return self.clearance(qq, hq)

            es = np.linspace(-0.2, 0.2, 81)
            vals = [f(e) for e in es]
            roots = []
            for i in range(len(es) - 1):
                if vals[i] * vals[i + 1] <= 0:
                    a, b, fa = es[i], es[i + 1], vals[i]
                    for _ in range(10):
                        mid = 0.5 * (a + b)
                        fm = f(mid)
                        if fa * fm <= 0:
                            b = mid
                        else:
                            a, fa = mid, fm
                    if abs(f(0.5 * (a + b))) < 0.004:   # skip jumps at cube edges
                        roots.append(0.5 * (a + b))
            if roots:
                # several surfaces can explain one touch: prefer a plausible calibration error
                e = min(roots, key=lambda r: min(abs(r), abs(abs(r) - 0.14) + 0.02))
                print("touch: shoulder offset estimate deg", [round(float(np.degrees(r)), 2) for r in roots])
                self.err = 0.0 if abs(e) < 0.022 else float(e)
                self.estimate = self.err
            else:
                print("touch: no consistent offset, min |clearance|", round(float(np.min(np.abs(vals))), 3))
        else:
            print("touch: no contact found", np.round(self.fk(self.q_meas_true())[0], 3))
        # come back up from the measured pose
        self.cmd = np.array(self.obs["qpos"][:7], dtype=float)
        cur, _ = self.cur_pose()
        yield from self.move_line(np.array([cur[0], cur[1], 0.89]), 0.1, speed=0.2)

    # ------------------------------------------------------------------ pick and place
    def grasp_offset(self):
        if "index" in self.limp:
            return 0.012
        if "middle" in self.limp:
            return -0.012
        return 0.0

    def pick(self, color, attempt):
        cube = self.block(color)
        psi = self.choose_psi(cube, self.yaw(color), self.others(color), cube[2] + 0.005, 0.90)
        R = Rdes(psi)
        self.psi = psi
        off = R[:, 2] * self.grasp_offset()
        dz = self.gz

        def goal(xoff, z):
            c = self.block(color)
            return np.array([c[0], c[1], z]) + off - R[:, 0] * xoff

        self.closure = 0.0
        yield from self.travel(goal(0.008, 0.90), psi)
        yield from self.wait_settled(0.6, 0.012)
        cube = self.block(color)
        zg = cube[2] + dz
        yield from self.move_line(goal(0.008, cube[2] + 0.055), psi, speed=0.18)
        yield from self.move_line(goal(0.008, zg), psi, speed=0.09)
        yield from self.wait_settled(0.6, 0.008)
        yield from self.move_line(goal(self.gx, zg), psi, speed=0.04)
        yield from self.wait_settled(0.4, 0.008)
        while self.closure < 1.0:
            self.closure = min(1.0, self.closure + 0.05)
            yield
        yield from self.wait(0.3 + self.delay * self.dt)
        # lift straight up
        cur, _ = self.cur_pose()
        yield from self.move_line(np.array([cur[0], cur[1], 0.905]), psi, speed=0.13)
        yield from self.wait_settled(0.6, 0.012)
        if self.block(color)[2] <= TABLE_Z + 0.065:
            return False
        # A crooked grip (cube tilted, off to one side, or held by its top edge) gets dragged
        # away on release: put the cube back and grasp it again.
        site, Rm = self.fk(self.q_meas_true())
        ih = Rm.T @ (self.block(color) - site)
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, np.array(self.obs["blocks"][color]["quat"], dtype=float))
        tilt = np.arccos(min(1.0, float(np.abs(mat[6:9]).max())))
        low = ih[1] > 0.019
        # with a limp finger the two-finger grip is always somewhat tilted
        crooked = tilt > 0.75 or ih[0] > 0.022 or abs(ih[2] + self.grasp_offset()) > 0.019
        if (low or crooked) and self.regrasps < 2:
            self.regrasps += 1
            if low:
                self.gz = max(-0.003, self.gz - 0.004)
            print("bad grip, regrasping: tilt", round(float(np.degrees(tilt))), "in hand", np.round(ih, 3))
            cur, _ = self.cur_pose()
            yield from self.move_line(np.array([cur[0], cur[1], zg + 0.01]), psi, speed=0.12)
            yield from self.wait_settled(0.5, 0.012)
            return False
        return True

    def place(self, color, dest):
        psi = self.psi
        R = Rdes(psi)
        cube = self.block(color)
        pg, _ = self.cur_pose()
        rel = pg - cube                      # hand position relative to held cube
        dst = self.block(dest)
        goal = dst + np.array([0, 0, 0.082])
        p = goal + rel
        q = self.ik(p, R, self.q_cmd_true(), 200)
        if self.ik_error(p, R, q) > 0.006 or self.collides_body(q):
            # rotate the wrist to a reachable heading
            psi = self.choose_psi(dst + np.array([0, 0, 0.05]), psi, self.others(color, dest),
                                  dst[2] + 0.06, p[2])
            Rn = Rdes(psi)
            rel = Rn @ (R.T @ rel)
            R = Rn
            self.psi = psi
            p = goal + rel
        yield from self.travel(p, psi, speed=0.25)
        yield from self.wait_settled(0.8, 0.012)

        gain = 0.07 if self.delay < 3 else 0.035
        p, _ = self.cur_pose()
        q = self.q_cmd_true()
        h = 0.082          # desired height of held cube above destination cube
        good = 0
        touching = 0
        for step in range(int(9.0 / self.dt)):
            # gap between the held cube's lowest corner and the destination's top
            mat = np.zeros(9)
            mujoco.mju_quat2Mat(mat, np.array(self.obs["blocks"][color]["quat"], dtype=float))
            cube = self.block(color)
            under = self.block(dest)
            gap = cube[2] - 0.025 * np.abs(mat[6:9]).sum() - under[2] - 0.025
            touching = touching + 1 if gap < 0.0012 else 0
            if touching >= 3 and h < 0.062 and np.linalg.norm(cube[:2] - under[:2]) < 0.012:
                break
            cube = self.block(color)
            dst = self.block(dest)
            if cube[2] < TABLE_Z + 0.04 and h > 0.07:
                return False                  # lost the cube
            want = dst + np.array([0, 0, h])
            e = want - cube
            exy = np.linalg.norm(e[:2])
            p = p + gain * np.clip(e, -0.04, 0.04)
            p[2] = max(p[2], dst[2] + 0.025)
            q = self.ik(p, R, q, 25)
            self.set_true(q)
            yield
            if exy < 0.006 or (h < 0.07 and exy < 0.011):
                slow = 0.022 if self.delay < 3 else 0.012
                h = max(0.047, h - (0.05 if h > 0.062 else slow) * self.dt)
            elif exy > 0.015 and h < 0.07:
                h = min(0.07, h + 0.03 * self.dt)
            if h <= 0.047 and abs(e[2]) < 0.006:
                good += 1
                if good > 20 + self.delay:
                    break
        # stop pressing: hold the pose that was executing when the cube touched down
        self.cmd = np.array(self.obs["arm_target"], dtype=float)
        yield from self.wait(0.2 + self.delay * self.dt)
        # release
        # Jump to just outside the fingers' current pose, so that fingers and thumb let go
        # together (ramping down would let the curled fingers shove the cube as the thumb leaves).
        h = np.array(self.obs["qpos"][7:14])
        base = min(h[i] for i, n in ((3, "index"), (5, "middle")) if n not in self.limp)
        self.closure = float(np.clip(base / 3.1 - 0.09, 0.0, 0.45))
        yield from self.wait(0.24 + self.delay * self.dt)
        while self.closure > 0.0:
            self.closure = max(0.0, self.closure - 0.06)
            yield
        yield from self.wait(0.2 + self.delay * self.dt)
        cur, psi = self.cur_pose()
        yield from self.move_line(cur - R[:, 0] * 0.004 + np.array([0, 0, 0.05]), psi, speed=0.1)
        cur, psi = self.cur_pose()
        yield from self.move_line(np.array([cur[0], cur[1], max(cur[2], 0.925)]), psi, speed=0.15)
        return True

    def stacked(self, color, dest):
        a, b = self.block(color), self.block(dest)
        return np.linalg.norm(a[:2] - b[:2]) < 0.02 and abs(a[2] - b[2] - 0.05) < 0.01

    def _run(self):
        color = self.task["target"]
        dest = self.task["destination"]
        yield from self.calibrate()
        attempt = 0
        while True:
            if self.stacked(color, dest):
                yield from self.wait(1.0)
                if self.stacked(color, dest):
                    yield from self.move_line(self.fk(self.home)[0], -0.35, speed=0.25)
                    while self.stacked(color, dest):
                        yield
                continue
            if self.block(color)[2] < TABLE_Z - 0.02:
                yield
                continue
            bad_grips = self.regrasps
            ok = yield from self.pick(color, attempt)
            attempt += 1
            if not ok:
                self.failed.append(self.psi)
                if self.regrasps == bad_grips:
                    # missed the cube altogether: maybe the touch calibration misled us
                    self.misses += 1
                    doubtful = self.estimate != 0.0 and abs(abs(self.estimate) - 0.14) > 0.02
                    if self.estimate != 0.0 and (self.misses >= 2 or doubtful):
                        self.err = 0.0 if self.err != 0.0 else self.estimate
                print("pick failed at t", round(self.obs["t"], 2), "cube", np.round(self.block(color), 3))
                self.closure = 0.0
                yield from self.wait(0.2 + self.delay * self.dt)
                cur, psi = self.cur_pose()
                yield from self.move_line(np.array([cur[0], cur[1], 0.90]), psi, speed=0.15)
                continue
            ok = yield from self.place(color, dest)
            if ok:
                yield from self.wait(0.6)
            print("place done", ok, "at t", round(self.obs["t"], 2), "rel",
                  np.round(self.block(color) - self.block(dest), 3))
