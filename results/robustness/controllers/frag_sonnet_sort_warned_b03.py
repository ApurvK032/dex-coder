import numpy as np
import mujoco

STEP = 0.075            # max joint change I command per control step
DEG = np.pi / 180.0


def rot_topdown(yaw, tilt=0.0):
    """Hand frame: x along fingers (heading yaw), y out of palm = down."""
    c, s = np.cos(yaw), np.sin(yaw)
    x = np.array([c * np.cos(tilt), s * np.cos(tilt), -np.sin(tilt)])
    y = np.array([-c * np.sin(tilt), -s * np.sin(tilt), -np.cos(tilt)])
    return np.column_stack([x, y, np.cross(x, y)])


def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-6:
        return 0.5 * v
    return a * v / (2 * np.sin(a) + 1e-12)


def expm(w):
    a = np.linalg.norm(w)
    if a < 1e-9:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.adr = np.array(robot.arm_qpos_adr)
        self.dof = np.array(robot.arm_dof_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.lo = np.array(robot.arm_lower, float)
        self.hi = np.array(robot.arm_upper, float)
        self.home = np.array(robot.home_arm, float)
        self.dt = robot.control_dt
        self.table = robot.table_height
        self.off = np.zeros(7)       # sensor offset: q_true = q_sensor - off
        self.locked = {}             # joint index -> sensor value
        self.q_cmd = self.home.copy()
        self.bias = np.zeros(7)      # integral correction added to targets
        self.closure = 0.0
        self.limp_index = False
        self.limp_middle = False
        self.touches = []
        self.hyps = []
        self.zero_resid = 0.0
        self.spot = None
        self.obs = None
        self._collect_hand_vertices()
        self.gen = self._policy()
        self.started = False

    # ------------------------------------------------------------------ io
    def act(self, obs):
        self.obs = obs
        try:
            if not self.started:
                self.started = True
                self.q_cmd = np.array(obs["arm_target"], float)
                next(self.gen)
            a = self.gen.send(None)
        except StopIteration:
            a = self._action()
        return a

    def _action(self):
        q = np.clip(self.q_cmd + self.bias, self.lo, self.hi)
        return np.r_[q, self.closure]

    def log(self, *a):
        print("[t=%.2f]" % self.obs["t"], *a)

    # ---------------------------------------------------------- kinematics
    def _collect_hand_vertices(self):
        m = self.m
        self.hand_geoms = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if not (name.startswith("right_hand") or name.startswith("right_wrist")):
                continue
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                V = np.array(m.mesh_vert[a:a + n], float)
                rad = 0.0
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                s = m.geom_size[g]
                V = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * s
                rad = 0.0
            else:
                V = np.zeros((1, 3))
                rad = float(m.geom_size[g][0])
            self.hand_geoms.append((g, V, rad))

    def fk(self, q_true, hand=None):
        d = self.d
        d.qpos[:] = self.m.qpos0
        d.qpos[self.adr] = q_true
        if hand is not None:
            d.qpos[self.hadr] = hand
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def hand_min_z(self, q_true, hand):
        self.fk(q_true, hand)
        z = 10.0
        for g, V, rad in self.hand_geoms:
            row = self.d.geom_xmat[g].reshape(3, 3)[2]
            z = min(z, float((V @ row).min()) + self.d.geom_xpos[g][2] - rad)
        return z

    def ik(self, p, R, q0, iters=60, wr=0.25, null=0.02):
        """q0 and result are in sensor coordinates."""
        lo = np.maximum(self.lo - self.off, self.lo) + 0.01
        hi = np.minimum(self.hi - self.off, self.hi) - 0.01
        hi[1] = min(hi[1], 0.05)    # beyond this the arm runs into the torso
        q = np.clip(q0 - self.off, lo, hi)
        free = np.ones(7)
        for j, v in self.locked.items():
            q[j] = v - self.off[j]
            free[j] = 0.0
        J = np.zeros((3, self.m.nv))
        Jr = np.zeros((3, self.m.nv))
        rest = self.home - self.off
        for _ in range(iters):
            x, Rc = self.fk(q)
            ep = p - x
            er = rotvec(R @ Rc.T)
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 3e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, J, Jr, self.sid)
            Ja = np.vstack([J[:, self.dof], wr * Jr[:, self.dof]]) * free
            e = np.r_[ep, wr * er]
            lam = 3e-5 + 0.05 * float(e @ e)    # Levenberg-Marquardt damping
            act = free.copy()
            for _k in range(3):                  # drop joints pushing into a limit
                Jk = Ja * act
                A = np.linalg.inv(Jk @ Jk.T + lam * np.eye(6))
                dq = Jk.T @ (A @ e)
                N = np.eye(7) - Jk.T @ A @ Jk
                dq += N @ (null * (rest - q) * act) * act
                stuck = ((q <= lo + 1e-6) & (dq < 0)) | ((q >= hi - 1e-6) & (dq > 0))
                if not (stuck & (act > 0)).any():
                    break
                act = act * ~stuck
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
            for j, v in self.locked.items():
                q[j] = v - self.off[j]
        x, Rc = self.fk(q)
        err = np.linalg.norm(p - x) + 0.1 * np.linalg.norm(rotvec(R @ Rc.T))
        return q + self.off, err

    def ik_best(self, p, R, q0=None):
        rng = np.random.default_rng(1)
        seeds = [self.q_cmd if q0 is None else q0, self.home]
        best = None
        for k in range(6):
            s = seeds[k] if k < len(seeds) else self.home + rng.normal(0, 0.5, 7)
            q, err = self.ik(p, R, s, iters=100)
            score = err + 0.006 * np.linalg.norm(q - self.home) + 0.3 * self.collides(q)
            if best is None or score < best[0]:
                best = (score, q, err)
            if k >= 2 and best[2] < 0.003 and best[0] < 0.03:
                break
        return best[1], best[2]

    def collides(self, q):
        """Does the arm at this posture run into the torso?"""
        d = self.d
        d.qpos[:] = self.m.qpos0
        d.qpos[self.adr] = q - self.off
        mujoco.mj_forward(self.m, d)
        for i in range(d.ncon):
            a = self.m.body(self.m.geom_bodyid[d.contact[i].geom1]).name
            b = self.m.body(self.m.geom_bodyid[d.contact[i].geom2]).name
            if a.startswith("torso") or b.startswith("torso"):
                return 1.0
        return 0.0

    def cmd_pose(self):
        return self.fk(self.q_cmd - self.off)

    def meas_pose(self):
        q = np.array(self.obs["qpos"][:7])
        return self.fk(q - self.off, self.obs["qpos"][7:])

    # ------------------------------------------------------------- motions
    def step_(self):
        yield self._action()

    def move_joints(self, q_goal, speed=1.6, stop=None, check=True):
        q0 = self.q_cmd.copy()
        dq = q_goal - q0
        if check and any(self.collides(q0 + s * dq) for s in np.linspace(0.15, 0.95, 9)):
            mid = q0 + 0.5 * dq
            mid[1] = max(mid[1] - 0.45, self.lo[1])   # swing out, away from the torso
            yield from self.move_joints(mid, speed, stop, check=False)
            yield from self.move_joints(q_goal, speed, stop, check=False)
            return
        n = max(1, int(np.ceil(np.abs(dq).max() / min(speed * self.dt, STEP))))
        for i in range(1, n + 1):
            self.q_cmd = q0 + dq * (i / n)
            yield self._action()
            if stop is not None and stop():
                return

    def move_line(self, p1, R1, speed=0.2, stop=None):
        p0, R0 = self.cmd_pose()
        w = rotvec(R1 @ R0.T)
        n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / (speed * self.dt),
                                   np.linalg.norm(w) / (1.5 * self.dt)))))
        path = []
        qp = self.q_cmd
        for i in range(1, n + 1):
            s = i / n
            q, err = self.ik(p0 + s * (p1 - p0), expm(s * w) @ R0, qp, iters=25, null=0.0)
            if err > 0.03 or np.abs(q - qp).max() > 0.35:
                # no smooth straight path: go there in joint space instead
                q_goal, _ = self.ik_best(p1, R1)
                yield from self.move_joints(q_goal, speed=0.8, stop=stop)
                return
            path.append(q)
            qp = q
        for q in path:
            dq = q - self.q_cmd
            k = max(1, int(np.ceil(np.abs(dq).max() / STEP)))
            q0 = self.q_cmd.copy()
            for j in range(1, k + 1):
                self.q_cmd = q0 + dq * (j / k)
                yield self._action()
                if stop is not None and stop():
                    return

    def settle(self, max_t=1.6, correct=True, tol=0.006):
        """Wait until the (possibly delayed) command has been executed and the arm is still."""
        t0 = self.obs["t"]
        good = 0
        n = 0
        while self.obs["t"] - t0 < max_t:
            yield self._action()
            n += 1
            tgt = np.clip(self.q_cmd + self.bias, self.lo, self.hi)
            arrived = np.abs(np.array(self.obs["arm_target"]) - tgt).max() < 0.006
            q = np.array(self.obs["qpos"][:7])
            still = np.abs(np.array(self.obs["qvel"][:7])).max() < 0.08
            if arrived and still:
                self.detect_locked(self.q_cmd)
                err = self.q_cmd - q
                for j in self.locked:
                    err[j] = 0
                if correct and np.abs(err).max() > tol:
                    # slow integral correction of sag (weak motors, friction)
                    big = np.abs(err) < 0.25
                    self.bias = np.clip(self.bias + 0.08 * err * big, -0.25, 0.25)
                    good = 0
                else:
                    good += 1
                    if good >= 3:
                        return

    def wait(self, secs):
        t0 = self.obs["t"]
        while self.obs["t"] - t0 < secs - 1e-6:
            yield self._action()

    def set_closure(self, target, rate=2.0):
        while abs(self.closure - target) > 1e-6:
            self.closure += float(np.clip(target - self.closure, -rate * self.dt, rate * self.dt))
            yield self._action()

    def wait_closure(self, extra):
        t0 = self.obs["t"]
        while abs(self.obs["closure"] - self.closure) > 0.02 and self.obs["t"] - t0 < 1.0:
            yield self._action()
        yield from self.wait(extra)

    # ------------------------------------------------------------- helpers
    def block(self, c):
        return np.array(self.obs["blocks"][c]["pos"], float)

    def pick_touch_spot(self):
        tgt = self.block(self.task["target"])
        cubes = [self.block(c)[:2] for c in self.obs["blocks"]]
        spots = []
        for x in np.arange(0.18, 0.261, 0.02):
            for y in np.arange(-0.36, -0.159, 0.02):
                p = np.array([x, y])
                clear = min(np.linalg.norm(p - c) for c in cubes)
                # a sensor error can shift the hand ~4 cm, so keep a wide berth
                score = -min(clear, 0.135) * 4 + np.linalg.norm(p - tgt[:2]) * 0.6 - x * 0.5
                spots.append((score, float(x), float(y)))
        spots.sort()
        return [np.array(s[1:]) for s in spots]

    # --------------------------------------------------------- calibration
    def calibrate(self, second=False):
        """Touch the table with the thumb tip to check the shoulder-pitch sensor."""
        yaw = (-20 if second else 10) * DEG
        R = rot_topdown(yaw)
        d = R[:, 0]
        # plan the second probe with the current estimate, so the hand goes where intended
        self.off = self.hyps[0].copy() if second and self.hyps else np.zeros(7)
        down = np.array([0, 0, -0.13])
        # thumb tip sits about 4.7 cm behind and 2.8 cm below the grasp site
        spots = self.pick_touch_spot()
        if second and self.spot is not None:
            spots = [p for p in spots if np.linalg.norm(p - self.spot) > 0.07] or spots
        for spot in spots[:12]:                    # where the thumb should touch
            p_hi = np.array([spot[0] + 0.047 * d[0], spot[1] + 0.047 * d[1], self.table + 0.028 + 0.055])
            q, err = self.ik_best(p_hi + [0, 0, 0.09], R)
            q_hi, e_hi = self.ik(p_hi, R, q, null=0.0)
            q_lo, e_lo = self.ik(p_hi + down, R, q_hi, null=0.0)
            if max(err, e_hi, e_lo) < 0.004:
                break
        self.spot = spot
        # finger health test on the way
        self.closure = 0.3
        yield from self.move_joints(q)
        yield from self.settle(max_t=1.4, correct=False)
        yield from self.wait_closure(0.2)
        hand = np.array(self.obs["qpos"][7:])
        self.limp_index = bool(hand[3] < 0.45)
        self.limp_middle = bool(hand[5] < 0.45)
        self.log("finger test", np.round(hand, 2), "limp idx/mid", self.limp_index, self.limp_middle)
        self.detect_locked(q)
        self.closure = 0.0
        yield from self.move_line(p_hi, R, speed=0.15)
        yield from self.settle(max_t=1.0)
        hits = {"n": 0, "q": None, "hand": None}
        hand0 = np.array(self.obs["qpos"][7:])

        cubes0 = {c: self.block(c) for c in self.obs["blocks"]}
        bumped = []

        moved = [0]

        def contact():
            far = any(np.linalg.norm(self.block(c) - p0) > 0.012 for c, p0 in cubes0.items())
            moved[0] = moved[0] + 1 if far else 0
            if moved[0] >= 2:
                bumped.append(True)          # touching a cube, not the table: stop at once
                return True
            # contact shows up as arm tracking error or as the thumb giving way
            tgt = np.array(self.obs["arm_target"]) - self.bias
            qm = np.array(self.obs["qpos"][:7])
            zt = self.fk(tgt - self.off)[0][2]
            zm = self.fk(qm - self.off)[0][2]
            bent = np.abs(np.array(self.obs["qpos"][7:10]) - hand0[:3]).max() > 0.032
            if zm - zt > 0.005 or bent:
                if hits["n"] == 0:
                    hits["q"] = qm.copy()
                    hits["hand"] = np.array(self.obs["qpos"][7:])
                hits["n"] += 1
            else:
                hits["n"] = 0
            return hits["n"] >= 2

        yield from self.move_line(p_hi + down, R, speed=0.05, stop=contact)
        if hits["n"] < 2:
            t0 = self.obs["t"]
            while self.obs["t"] - t0 < 0.8 and not contact():
                yield self._action()
        if bumped:
            self.log("bumped a cube while probing")
            self.q_cmd = np.array(self.obs["qpos"][:7], float)
            up, Ru = self.cmd_pose()
            up[2] = self.table + 0.15
            yield from self.move_line(up, Ru, speed=0.25)
            if not second:
                yield from self.calibrate(second=True)
            return
        if hits["n"] >= 2:
            self.solve_offset(hits["q"], hits["hand"])
        else:
            # only a hand that is much higher than it reports can miss the table
            self.log("no table contact: assuming the shoulder reads +8 deg")
            self.off = np.zeros(7)
            self.off[0] = 8 * DEG
            self.hyps = [self.off.copy()]
            self.zero_resid = 1.0
        # go back up
        self.q_cmd = np.array(self.obs["qpos"][:7], float)
        p, _ = self.cmd_pose()
        p[2] = self.table + 0.14
        yield from self.move_line(p, R, speed=0.2)

    def solve_offset(self, q, hand):
        def f(a):
            qq = q.copy()
            qq[0] -= a
            return self.hand_min_z(qq, hand) - self.table

        self.touches.append((q, hand))

        def height(off, m):
            return self.hand_min_z(m[0] - off, m[1]) - self.table

        def resid(off):
            return float(np.sqrt(np.mean([height(off, m) ** 2 for m in self.touches])))

        def unit(j, a):
            off = np.zeros(7)
            off[j] = a
            return off

        hyps = [(np.zeros(7), 0.0)]              # (offset, prior penalty in metres)
        for j, prior in ((0, 0.003), (1, 0.006), (2, 0.006), (3, 0.006)):
            for a in (8 * DEG, -8 * DEG):
                hyps.append((unit(j, a), prior))
        grid = np.linspace(-0.22, 0.22, 45)      # other size of shoulder-pitch error
        best_a = min(grid, key=lambda a: resid(unit(0, a)) + 0.004 * abs(a))
        if abs(best_a) > 3 * DEG:
            hyps.append((unit(0, best_a), 0.007))
        ranked = sorted((resid(o) + p, k, o, resid(o)) for k, (o, p) in enumerate(hyps))
        self.hyps = [o for sc, k, o, r in ranked if r < 0.015] or [ranked[0][2]]
        self.zero_resid = resid(np.zeros(7))
        self.off = self.hyps[0].copy()
        self.log("table contact: height error if healthy %.4f -> sensor offsets (deg) %s"
                 % (height(np.zeros(7), (q, hand)), np.round(self.off[:4] / DEG, 1)))

    def detect_locked(self, q_goal):
        q = np.array(self.obs["qpos"][:7])
        err = np.abs(q - q_goal)
        for j in range(7):
            moved, wanted = abs(q[j] - self.home[j]), abs(q_goal[j] - self.home[j])
            never_moved = moved < 0.1 and moved < 0.3 * wanted
            if j not in self.locked and never_moved and err[j] > 0.22 \
                    and abs(self.obs["arm_target"][j] - q_goal[j]) < 0.05:
                self.locked[j] = float(q[j])
                self.bias[j] = 0.0
                self.log("joint", j, "seems stuck at", round(float(q[j]), 3))

    # --------------------------------------------------------------- grasp
    def plan_grasp(self, attempt):
        c = self.task["target"]
        pos = self.block(c)
        yaw = float(self.obs["blocks"][c]["yaw"])
        others = [self.block(o)[:2] for o in self.obs["blocks"] if o != c]
        sz = 0.0
        if self.limp_index:
            sz = -0.0145
        elif self.limp_middle:
            sz = 0.0145
        rel = np.array([0.0, 0.007, sz])     # cube centre in the hand frame
        opts = []
        for k in range(-4, 5):
            a = yaw + k * np.pi / 2
            a = (a + np.pi) % (2 * np.pi) - np.pi
            if not (-75 * DEG < a < 100 * DEG):
                continue
            if any(abs(a - o[1]) < 1e-3 for o in opts):
                continue
            R = rot_topdown(a)
            p = pos - R @ rel
            q1, e1 = self.ik_best(p, R)
            q2, e2 = self.ik_best(p + [0, 0, 0.1], R)
            col = self.collides(q1) + self.collides(q2)
            thumb = pos[:2] - 0.052 * R[:2, 0]
            clear = min(np.linalg.norm(thumb - o) for o in others)
            score = abs(a - 10 * DEG) * 0.3 + 100 * max(e1, e2) + 25 * max(0, 0.055 - clear) + 3 * col
            # the fingers reach ~10 cm ahead and catch on a bin wall while curling
            reach = 0.0
            for b in self.r.bin_xy.values():
                for r in (0.07, 0.09, 0.105):
                    tip = pos[:2] + r * R[:2, 0]
                    gap = np.max(np.abs(tip - np.array(b))) - (self.r.bin_inner_half_size + 0.012)
                    reach = max(reach, float(np.clip(-gap / 0.02 + 0.5, 0, 1)))
            score += 2.0 * reach
            # near a wall, grasp a little higher so the curling fingers pass over it
            lift_h = 0.016 * reach
            r2 = rel + np.array([0, lift_h, 0])
            p = pos - R @ r2
            opts.append((score, a, R, p, r2))
        opts.sort(key=lambda o: o[0])
        pick = opts[0]
        if attempt % 2 == 1 and len(opts) > 1 and opts[1][0] < opts[0][0] + 2.0:
            pick = opts[1]
        return pick[1], pick[2], pick[3], pick[4]

    def grasp(self, attempt):
        c = self.task["target"]
        yaw, R, p, rel = self.plan_grasp(attempt)
        self.log("grasp attempt", attempt, "cube", np.round(self.block(c), 3), "yaw %.0f" % (yaw / DEG))
        hover = p + [0, 0, 0.11]
        hover[2] = max(hover[2], self.table + 0.14)
        q, err = self.ik_best(hover, R)
        cur = self.cmd_pose()[0]
        if np.linalg.norm(cur - self.fk(self.home - self.off)[0]) < 0.05:
            yield from self.move_joints(q)
        else:
            if cur[2] < self.table + 0.13:
                yield from self.move_line(np.array([cur[0], cur[1], self.table + 0.15]), self.cmd_pose()[1], speed=0.25)
            yield from self.move_line(hover, R, speed=0.3)
            if np.linalg.norm(self.cmd_pose()[0] - hover) > 0.01:
                yield from self.move_joints(q)
        yield from self.set_closure(0.0)
        yield from self.settle()
        # refresh the cube pose, then go straight down
        yaw, R, p, rel = self.plan_grasp(attempt)
        above = p + [0, 0, 0.06]
        yield from self.move_line(above, R, speed=0.2)
        yield from self.settle(max_t=1.2)
        yield from self.move_line(p, R, speed=0.12)
        yield from self.settle(max_t=1.4)
        meas = self.meas_pose()[0]
        self.log("at grasp: pos err", np.round(meas - p, 3), "cube", np.round(self.block(c), 3))
        yield from self.set_closure(1.0, rate=1.5)
        yield from self.wait_closure(0.3)
        lift = self.cmd_pose()[0]
        lift[2] = self.table + 0.17
        yield from self.move_line(lift, R, speed=0.2)
        yield from self.settle(max_t=1.2, correct=False)
        ok = self.block(c)[2] > self.table + 0.09
        self.log("lifted" if ok else "grasp failed", "cube", np.round(self.block(c), 3))
        return ok, yaw

    def holding(self):
        c = self.task["target"]
        p = self.meas_pose()[0]
        return np.linalg.norm(self.block(c) - p) < 0.075 and self.block(c)[2] > self.table + 0.035

    # --------------------------------------------------------------- place
    def place(self, grasp_yaw):
        c = self.task["target"]
        bx, by = self.r.bin_xy[self.task["destination"]]
        base = float(np.clip(grasp_yaw, -20 * DEG, 20 * DEG))
        best = None
        for a in [base, 0.0, -15 * DEG, 15 * DEG, -30 * DEG]:
            Ra = rot_topdown(a)
            e = max(self.ik_best(np.array([bx, by, self.table + h]), Ra)[1] for h in (0.07, 0.145))
            score = 100 * e + 0.2 * abs(a - grasp_yaw)
            if best is None or score < best[0]:
                best = (score, Ra)
        R = best[1]
        ps, Rs = self.meas_pose()
        rel = Rs.T @ (self.block(c) - ps)      # cube in hand frame, as seen
        above = np.array([bx, by, self.table + 0.145])
        p = above - R @ rel
        yield from self.move_line(p, R, speed=0.25)
        yield from self.settle(max_t=1.3, correct=False)
        if not self.holding():
            self.log("lost the cube on the way", np.round(self.block(c), 3))
            return False
        # visual servo on the cube position
        corr = above - self.block(c)
        corr[2] = 0
        self.log("over bin, cube error", np.round(corr, 3))
        p = p + corr
        low = p.copy()
        low[2] += (self.table + 0.063) - above[2]
        yield from self.move_line(low, R, speed=0.14)
        yield from self.settle(max_t=1.2, correct=False)
        err = np.array([bx, by]) - self.block(c)[:2]
        if np.linalg.norm(err) > 0.012:
            self.log("servo", np.round(err, 3))
            low[:2] += err
            yield from self.move_line(low, R, speed=0.08)
            yield from self.settle(max_t=0.9, correct=False)
        self.log("release, cube", np.round(self.block(c), 3))
        yield from self.set_closure(0.0, rate=1.5)
        yield from self.wait_closure(0.2)
        up = self.cmd_pose()[0]
        up[2] = self.table + 0.17
        yield from self.move_line(up, R, speed=0.15)
        yield from self.wait(0.8)
        return True

    def in_bin(self):
        c = self.task["target"]
        bx, by = self.r.bin_xy[self.task["destination"]]
        p = self.block(c)
        h = self.r.bin_inner_half_size
        return abs(p[0] - bx) < h and abs(p[1] - by) < h and p[2] < self.table + self.r.bin_wall_height

    def _policy(self):
        yield
        yield from self.calibrate()
        if 0.006 < self.zero_resid < 0.9:      # something is off: probe a second place
            yield from self.calibrate(second=True)
        attempt = 0
        while True:
            # after repeated misses try the other explanations of the table touch
            order = [0, 0, 1, 0, 2, 1, 3] if self.zero_resid > 0.006 else [0, 0, 0, 1, 0, 2, 0]
            if self.hyps:
                k = order[attempt % len(order)]
                self.off = self.hyps[k % len(self.hyps)].copy()
            ok, yaw = yield from self.grasp(attempt)
            attempt += 1
            if ok:
                yield from self.place(yaw)
                if self.in_bin():
                    self.log("done")
                    while self.in_bin():
                        yield self._action()
            else:
                yield from self.set_closure(0.0)
                cur, R = self.cmd_pose()
                cur[2] = self.table + 0.15
                yield from self.move_line(cur, R, speed=0.25)
                if attempt == 3 and self.obs["t"] < 17:
                    yield from self.calibrate(second=True)
