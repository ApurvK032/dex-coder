import numpy as np
import mujoco

TABLE = 0.78
MARGIN = 0.02


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def topdown(yaw):
    """Grasp-site frame: x = pinch axis (horizontal), y = down, z = x cross y."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0])
    y = np.array([0, 0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


def tilted(yaw, t):
    """Top-down frame tipped by t about the pinch axis (keeps the pinch level)."""
    R = topdown(yaw)
    c, s = np.cos(t), np.sin(t)
    y, z = R[:, 1], R[:, 2]
    return np.column_stack([R[:, 0], c * y + s * z, c * z - s * y])


def rot_err(R, Rt):
    """World-frame rotation vector taking R to Rt."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (Rt @ R.T).flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def rot_interp(R0, R1, s):
    v = rot_err(R0, R1)
    a = np.linalg.norm(v)
    if a < 1e-6:
        return R1
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, v / a, a * s)
    M = np.zeros(9)
    mujoco.mju_quat2Mat(M, q)
    return M.reshape(3, 3) @ R0


def wrap(a, period=2 * np.pi):
    return (a + period / 2) % period - period / 2


class Controller:
    release_seq = ((0.8, 1), (0.6, 1), (0.4, 1), (0.2, 1), (0.0, 5))

    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.adr = np.array(robot.arm_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.lo = np.array(robot.arm_lower, float)
        self.hi = np.array(robot.arm_upper, float)
        self.home = np.array(robot.home_arm, float)
        self.dt = robot.control_dt
        self.jp = np.zeros((3, self.m.nv))
        self.jr = np.zeros((3, self.m.nv))
        self.offset = np.zeros(7)      # reading = true + offset
        self.q_plan = self.home.copy()  # planned true joint target
        self.cmd = self.home.copy()     # last sent command (reading frame)
        self.closure = 0.0
        self.sent = []
        self.delay_scores = np.zeros(16)
        self.delay = 0
        self.limp_index = False
        self.limp_middle = False
        self.failed_yaws = []
        self.obs = None
        self.gen = None
        self.arm_bodies = set()
        self.cube_bodies = set()
        for i in range(self.m.nbody):
            n = self.m.body(i).name
            if n.startswith(("right_shoulder", "right_elbow", "right_wrist", "right_hand")):
                self.arm_bodies.add(i)
            if n.startswith("block"):
                self.cube_bodies.add(i)
        self.kd = np.array([20.7, 14.9, 14.4, 13.6, 4.7, 7.7, 6.3])
        self.hand_geoms = []
        for i in range(self.m.ngeom):
            bn = self.m.body(self.m.geom_bodyid[i]).name
            if self.m.geom_contype[i] and (bn.startswith("right_hand") or bn == "right_wrist_yaw_link"):
                if self.m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = self.m.geom_dataid[i]
                    a, n = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
                    self.hand_geoms.append((i, np.array(self.m.mesh_vert[a:a + n], float)))

    # ---------------- kinematics ----------------
    def fk(self, q, hand=None):
        self.d.qpos[self.adr] = q
        if hand is not None:
            self.d.qpos[self.hadr] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=8, rest=None):
        q = q0.copy()
        rest = q0 if rest is None else rest
        lo, hi = self.lo + MARGIN - np.minimum(self.offset, 0), self.hi - MARGIN - np.maximum(self.offset, 0)
        for _ in range(iters):
            P, M = self.fk(q)
            e = np.r_[p - P, 0.25 * rot_err(M, R)]
            if np.linalg.norm(e) < 2e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
            J = np.vstack([self.jp[:, self.dadr], 0.25 * self.jr[:, self.dadr]])
            free = np.ones(7)
            for _k in range(3):
                Jf = J * free
                Ji = Jf.T @ np.linalg.inv(Jf @ Jf.T + 1e-4 * np.eye(6))
                dq = Ji @ e + free * ((np.eye(7) - Ji @ Jf) @ (0.05 * (rest - q)))
                # joints that would run past a limit are frozen and the rest re-solved
                stuck = ((q + dq > hi) & (q >= hi - 0.01)) | ((q + dq < lo) & (q <= lo + 0.01))
                if not stuck.any():
                    break
                free[stuck] = 0.0
            n = np.abs(dq).max()
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, lo, hi)
        return q

    def ik_full(self, p, R, seed=None):
        q = self.ik(p, R, self.q_plan if seed is None else seed, iters=60, rest=self.home)
        best, bc = q, self.ik_cost(q, p, R)
        if bc > 0.004:
            rng = np.random.default_rng(1)
            seeds = [self.home] + [0.5 * (rng.uniform(self.lo, self.hi) + self.home) for _ in range(8)]
            for s in seeds:
                q = self.ik(p, R, np.clip(s, self.lo, self.hi), iters=60, rest=self.home)
                c = self.ik_cost(q, p, R)
                if c < bc - 0.002:
                    best, bc = q, c
                if bc < 0.004:
                    break
        return best, bc

    def ik_cost(self, q, p, R):
        P, M = self.fk(q)
        c = np.linalg.norm(P - p) + 0.1 * np.linalg.norm(rot_err(M, R))
        return c + (0.05 if self.self_hit(q) else 0.0)

    def self_hit(self, q):
        """Does the arm, at these joint angles, touch the body or the table?"""
        self.fk(q)
        mujoco.mj_collision(self.m, self.d)
        for i in range(self.d.ncon):
            g = self.d.contact[i].geom
            a = self.m.geom_bodyid[g[0]] in self.arm_bodies
            b = self.m.geom_bodyid[g[1]] in self.arm_bodies
            if a != b and self.m.geom_bodyid[g[1] if a else g[0]] not in self.cube_bodies:
                return True
        return False

    def true_q(self):
        return np.array(self.obs["qpos"][:7]) - self.offset

    def hand_q(self):
        return np.array(self.obs["qpos"][7:14])

    def lowest_point(self, q):
        self.fk(q, self.hand_q())
        z = 10.0
        for i, V in self.hand_geoms:
            M = self.d.geom_xmat[i]
            z = min(z, (V @ M[6:9]).min() + self.d.geom_xpos[i][2])
        return z

    # ---------------- low-level stepping ----------------
    def act(self, obs):
        self.obs = obs
        self.update_delay()
        if self.gen is None:
            self.gen = self.run()
        try:
            return next(self.gen)
        except StopIteration:
            self.gen = self.idle()
            return next(self.gen)

    def update_delay(self):
        if len(self.sent) > 15:
            at = np.array(self.obs["arm_target"])
            errs = np.array([np.abs(at - self.sent[-1 - d]).sum() for d in range(16)])
            if errs.max() - errs.min() > 0.05:
                self.delay_scores += np.minimum(errs, 0.3)
                self.delay = int(np.argmin(self.delay_scores))

    def action(self):
        want = self.q_plan + self.offset
        self.cmd = np.clip(self.cmd + np.clip(want - self.cmd, -0.078, 0.078), self.lo, self.hi)
        self.sent.append(self.cmd.copy())
        return np.r_[self.cmd, self.closure]

    def hold(self, steps):
        for _ in range(steps):
            yield self.action()

    def idle(self):
        while True:
            yield self.action()

    def settle(self, tol=0.01, max_steps=30):
        yield from self.hold(2 + self.delay)
        for _ in range(max_steps):
            err = np.abs(np.array(self.obs["qpos"][:7]) - (self.q_plan + self.offset)).max()
            vel = np.abs(np.array(self.obs["qvel"][:7])).max()
            if err < tol and vel < 0.08:
                break
            yield self.action()

    def move_joint(self, q_goal, speed=1.4, level=False):
        """Joint interpolation; with level=True the hand never dips below the
        straight line between the start and end heights (cubes are below)."""
        q0 = self.q_plan.copy()
        n = max(1, int(np.ceil(np.abs(q_goal - q0).max() / (speed * self.dt))))
        z0 = self.fk(q0)[0][2]
        z1 = self.fk(q_goal)[0][2]
        for i in range(1, n + 1):
            s = i / n
            s = 0.5 * s + 0.5 * s * s * (3 - 2 * s)
            q = q0 + (q_goal - q0) * s
            if level and i < n:
                P, M = self.fk(q)
                z = z0 + (z1 - z0) * s
                if P[2] < z - 0.005:
                    q = self.ik(np.array([P[0], P[1], z]), M, q, iters=6)
            self.q_plan = q
            yield self.action()

    def cart_path(self, p, R, speed):
        """Generator of planned joint targets along a straight line to (p, R)."""
        p0, R0 = self.fk(self.q_plan)
        dist = np.linalg.norm(p - p0)
        ang = np.linalg.norm(rot_err(R0, R))
        n = max(1, int(np.ceil(max(dist / (speed * self.dt), ang / (1.5 * self.dt)))))
        for i in range(1, n + 1):
            s = i / n
            yield self.ik(p0 + (p - p0) * s, rot_interp(R0, R, s), self.q_plan)

    def move(self, p, R, speed=0.2, settle=True, tol=0.01):
        for q in self.cart_path(p, R, speed):
            self.q_plan = q
            yield self.action()
        self.q_plan = self.ik(p, R, self.q_plan, iters=20)
        if settle:
            yield from self.settle(tol=tol)

    # ---------------- task ----------------
    def cube(self, name):
        return np.array(self.obs["blocks"][name]["pos"], float)

    def cube_yaw(self, name):
        return float(self.obs["blocks"][name]["yaw"])

    def run(self):
        yield from self.calibrate()
        while True:
            ok = yield from self.pick_and_place()
            if ok:
                yield from self.hold(25)

    # ---- table touch to find a shoulder-pitch reading error ----
    def calib_spot(self):
        """A place to touch the table with the thumb, well away from the cubes."""
        cubes = [self.cube(c)[:2] for c in ("red", "green", "blue")]
        tgt = self.cube(self.task["target"])[:2]
        cands = []
        # x stays well inside the table edge (0.14) even if the hand is 4 cm off
        for x in np.arange(0.25, 0.331, 0.02):
            for y in np.arange(-0.40, -0.04, 0.02):
                for yaw in (0.6, 0.1, 1.1):
                    p = np.array([x, y])
                    ax = np.array([np.cos(yaw), np.sin(yaw)])
                    errs = [np.array([e, 0.0]) for e in (-0.035, 0.0, 0.035)]
                    d_thumb = min(np.linalg.norm(p + e - 0.05 * ax - c) for c in cubes for e in errs)
                    d_hand = min(np.linalg.norm(p + e + 0.01 * ax - c) for c in cubes for e in errs)
                    score = 4 * min(d_thumb - 0.07, 0.02) + 4 * min(d_hand - 0.065, 0.02) \
                        - 0.15 * np.linalg.norm(p - tgt) - 0.01 * abs(yaw - 0.6)
                    cands.append((score, x, y, yaw))
        cands.sort(reverse=True)
        for score, x, y, yaw in cands[:60]:
            R = topdown(yaw)
            p = np.array([x, y, 0.94])
            q, c = self.ik_full(p, R, self.home)
            q2, c2 = self.ik_full(p - [0, 0, 0.11], R, q)
            if c < 0.006 and c2 < 0.006 and np.abs(q - q2).max() < 0.9 and q2[3] < 1.9:
                break
        return p, q, R

    def calibrate(self):
        p, q, R = self.calib_spot()
        # flex the fingers on the way, to find a finger that does not respond
        self.closure = 0.3
        yield from self.move_joint(q)
        yield from self.settle()
        yield from self.hold(4)
        h = self.hand_q()
        self.limp_index = h[3] < 0.3
        self.limp_middle = h[5] < 0.3
        self.closure = 0.0
        yield from self.hold(3)
        # start with the lowest point of the hand about 6 cm above the table
        low = self.lowest_point(self.q_plan)
        p = p + np.array([0, 0, TABLE + 0.068 - low])
        yield from self.move(p, R, speed=0.15)
        start_cubes = [self.cube(c) for c in ("red", "green", "blue")]
        speed = 0.05 if self.delay < 3 else 0.03
        goal = p - np.array([0, 0, 0.125])
        res = []
        contact_q = None
        count = 0
        for qn in self.cart_path(goal, R, speed):
            self.q_plan = qn
            yield self.action()
            qread = np.array(self.obs["qpos"][:7])
            # servo deflection not explained by the motion itself = contact torque
            r = qread - np.array(self.obs["arm_target"]) + self.kd / 500.0 * np.array(self.obs["qvel"][:7])
            res.append(r)
            k = len(res) - self.delay
            if k >= 9:
                base = np.mean(res[self.delay + 3:self.delay + 8], axis=0)
                self.fk(self.true_q())
                mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
                jz = self.jp[2, self.dadr][:4]
                force = 500.0 * jz @ (r - base)[:4] / (jz @ jz)
                count = count + 1 if force > 5.0 else 0
                if count >= 2 or force > 14.0:
                    low = self.lowest_point(self.true_q())
                    print("contact t=%.2f force=%.1f low=%.3f" % (self.obs["t"], force, low))
                    moved = max(np.linalg.norm(self.cube(c) - s) for c, s in
                                zip(("red", "green", "blue"), start_cubes))
                    if moved > 0.004:
                        print("touched a cube instead of the table")
                        break
                    if abs(low - TABLE) < 0.05:
                        contact_q = qread
                        break
                    count = 0
        if contact_q is not None:
            self.solve_offset(contact_q)
        else:
            print("no table contact")
        # lift straight up, in the corrected frame
        self.q_plan = self.true_q()
        P, M = self.fk(self.q_plan)
        yield from self.move(P + np.array([0, 0, 0.09]), R, speed=0.2, settle=False)

    def goto(self, p, R, tol=0.008, speed=1.4):
        """Joint-space move to a pose."""
        q, _ = self.ik_full(p, R, self.q_plan)
        yield from self.move_joint(q, speed, level=True)
        yield from self.settle(tol=tol)

    def solve_offset(self, qread):
        def f(b):
            q = qread.copy()
            q[0] -= b
            return self.lowest_point(q) - (TABLE - 0.001)
        a, c = -0.3, 0.3
        fa, fc = f(a), f(c)
        if fa * fc > 0:
            print("offset solve failed", fa, fc)
            return
        for _ in range(30):
            mid = 0.5 * (a + c)
            fm = f(mid)
            if fm * fa > 0:
                a, fa = mid, fm
            else:
                c = mid
        b = 0.5 * (a + c)
        print("t=%.2f delay=%d shoulder offset estimate %.2f deg" % (self.obs["t"], self.delay, np.degrees(b)))
        if abs(b) > 0.03:
            self.offset[0] = b

    # ---- pick and place ----
    def grasp_z_shift(self):
        # sideways offset (hand z) of the hand from the cube: centre the cube
        # between the thumb and whichever fingers work
        if self.limp_index and not self.limp_middle:
            return 0.012
        if self.limp_middle and not self.limp_index:
            return -0.012
        return -0.003

    def crowding(self, cube_p, yaw):
        """Penalty if a neighbouring cube is where the thumb or fingers come down."""
        ax = np.array([np.cos(yaw), np.sin(yaw)])
        cost = 0.0
        for n in ("red", "green", "blue"):
            if n == self.task["target"]:
                continue
            c = self.cube(n)[:2]
            d_thumb = np.linalg.norm(cube_p[:2] - 0.05 * ax - c)
            d_finger = np.linalg.norm(cube_p[:2] + 0.055 * ax - c)
            cost += 40 * max(0.065 - d_thumb, 0) + 30 * max(0.065 - d_finger, 0)
        return cost

    def choose_yaw(self, cube_p, cube_yaw, dest_p, dest_yaw):
        """Pick (grasp rotation, place rotation) that the arm can reach."""
        mid = 0.75
        sh = self.grasp_z_shift()
        base = cube_yaw % (np.pi / 2)
        # place with the cube faces lined up with the destination's
        pbase = base + wrap(dest_yaw - cube_yaw, np.pi / 2)
        pyaws = [pbase + k * np.pi / 4 for k in range(-4, 5)]
        pyaws = [a for a in pyaws if -0.6 < a < 2.2]
        cands = []
        for k in (-1, 0, 1):
            yaw = base + k * np.pi / 2
            if -0.6 < yaw < 2.2:
                for tilt in (0.0, 0.35, -0.35):
                    c = abs(yaw - mid) + 4.0 * abs(tilt) + self.crowding(cube_p, yaw)
                    c += 1.0 * sum(abs(wrap(yaw - f)) < 0.3 for f in self.failed_yaws)
                    cands.append((c, yaw, tilt))
        best = None
        for prior, yaw, tilt in sorted(cands):
            if best is not None and prior >= best[0]:
                break
            R = tilted(yaw, tilt)
            c = prior
            for dz in (0.022, 0.13):
                q, e = self.ik_full(cube_p + [0, 0, dz] + sh * R[:, 2], R, self.home)
                c += max(e - 0.003, 0) * 100
            if best is None or c < best[0]:
                best = (c, R, tilt)
        R, tilt = best[1], best[2]
        # same tip as the grasp (only a turn about the vertical), so the cube stays level
        pcands = []
        for pyaw in pyaws:
            off_face = abs(wrap(pyaw - pbase, np.pi / 2))
            pcands.append((0.5 * abs(pyaw - mid) + 0.5 * off_face, pyaw))
        pbest = None
        for prior, pyaw in sorted(pcands):
            if pbest is not None and prior >= pbest[0]:
                break
            Rp = tilted(pyaw, tilt)
            c = prior
            for dz in (0.072, 0.12):
                q, e = self.ik_full(dest_p + [0, 0, dz] + sh * Rp[:, 2], Rp, self.home)
                c += max(e - 0.003, 0) * 100
            if pbest is None or c < pbest[0]:
                pbest = (c, Rp)
        return R, pbest[1]

    def level(self, Rp, name):
        """Turn the place pose so that the held cube's lowest face comes down flat."""
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, np.array(self.obs["blocks"][name]["quat"], float))
        Rc = mat.reshape(3, 3)
        axes = np.column_stack([Rc, -Rc])
        up = Rp @ (self.fk(self.true_q())[1].T @ axes[:, np.argmax(axes[2])])
        ax = np.cross(up, [0, 0, 1.0])
        ang = np.arctan2(np.linalg.norm(ax), up[2])
        if 0.01 < ang < 0.7:
            fix = np.zeros(4)
            mujoco.mju_axisAngle2Quat(fix, ax / np.linalg.norm(ax), ang)
            F = np.zeros(9)
            mujoco.mju_quat2Mat(F, fix)
            Rp = F.reshape(3, 3) @ Rp
        return Rp

    def pick_and_place(self):
        tgt, dst = self.task["target"], self.task["destination"]
        slow = self.delay >= 3
        cp = self.cube(tgt)
        dp = self.cube(dst)
        R, Rp = self.choose_yaw(cp, self.cube_yaw(tgt), dp, self.cube_yaw(dst))
        yaw = np.arctan2(R[1, 0], R[0, 0])
        shift = self.grasp_z_shift() * R[:, 2]
        # ---- approach
        self.closure = 0.0
        hover = np.array([cp[0], cp[1], 0.915]) + shift
        P, M = self.fk(self.q_plan)
        if P[2] < 0.90:
            yield from self.move(np.array([P[0], P[1], 0.915]), M, speed=0.25, settle=False)
        yield from self.goto(hover, R)
        cp = self.cube(tgt)
        hover = np.array([cp[0], cp[1], 0.915]) + shift
        grasp = np.array([cp[0], cp[1], cp[2] + 0.02]) + shift
        yield from self.move(hover, R, speed=0.1, settle=False)
        yield from self.move(grasp, R, speed=0.08 if slow else 0.14, tol=0.006)
        if np.linalg.norm(self.cube(tgt)[:2] - cp[:2]) > 0.015:
            print("cube disturbed on approach", np.round(self.cube(tgt) - cp, 3))
            self.failed_yaws.append(yaw)
            yield from self.move(hover, R, speed=0.15, settle=False)
            return False
        # ---- close
        for i in range(1, 16):
            self.closure = i / 15
            yield self.action()
        yield from self.hold(6 + self.delay)
        # ---- lift
        up = np.array([grasp[0], grasp[1], 0.94])
        yield from self.move(up, R, speed=0.15 if slow else 0.2)
        P, M = self.fk(self.true_q())
        c = self.cube(tgt)
        v = M.T @ (c - P)
        held = c[2] > TABLE + 0.07 and np.linalg.norm(v) < 0.08
        flat = np.zeros(9)
        mujoco.mju_quat2Mat(flat, np.array(self.obs["blocks"][tgt]["quat"], float))
        tilt = np.degrees(np.arccos(min(1.0, np.abs(flat[6:9]).max())))
        good = held and abs(v[0] + 0.008) < 0.03 and tilt < 42
        if not good and (not held or self.obs["t"] < 15):
            print("t=%.2f grasp failed; held" % self.obs["t"], held, "in hand", np.round(v, 3), "tilt %.0f" % tilt)
            self.failed_yaws.append(yaw)
            if held:  # put it back down gently
                yield from self.move(grasp, R, speed=0.1, settle=True)
            for i in range(1, 6):
                self.closure = max(0.0, self.closure - 0.2)
                yield self.action()
            yield from self.hold(4 + self.delay)
            P, M = self.fk(self.q_plan)
            yield from self.move(np.array([P[0], P[1], 0.93]), R, speed=0.15, settle=False)
            return False
        print("t=%.2f grasped, cube in hand frame" % self.obs["t"], np.round(v, 3), "tilt %.0f" % tilt)
        # ---- carry: aim the cube (observed), not the hand
        dp = self.cube(dst)
        Pp, Mp = self.fk(self.q_plan)
        Rp = self.level(Rp, tgt)
        off = Mp.T @ (self.cube(tgt) - Pp)   # includes any residual calibration error
        goal_c = np.array([dp[0], dp[1], dp[2] + 0.05 + 0.045])
        site = goal_c - Rp @ off
        yield from self.goto(site, Rp, speed=0.8)
        # the cube may have turned in the grip on the way: level it once more
        Rp = self.level(Rp, tgt)
        Pp, Mp = self.fk(self.true_q())
        off = Mp.T @ (self.cube(tgt) - Pp)
        site = goal_c - Rp @ off
        yield from self.move(site, Rp, speed=0.1, settle=False)
        for dz, tol_xy, spd in ((0.045, 0.006, 0.1), (0.012, 0.004, 0.08), (-0.002, 0.004, 0.04)):
            dp = self.cube(dst)
            goal_c = np.array([dp[0], dp[1], dp[2] + 0.05 + dz])
            err = goal_c - self.cube(tgt)
            if np.linalg.norm(self.cube(tgt) - self.fk(self.true_q())[0]) > 0.09:
                print("lost cube while carrying")
                self.closure = 0.0
                return False
            site = site + np.clip(err, -0.06, 0.06)
            yield from self.move(site, Rp, speed=spd, tol=0.006)
            err = goal_c - self.cube(tgt)
            if np.linalg.norm(err[:2]) > tol_xy:
                site = site + np.clip(err, -0.04, 0.04) * np.array([1, 1, 1.0 if dz > 0 else 0.0])
                yield from self.move(site, Rp, speed=0.04, tol=0.005)
        print("t=%.2f release, cube error" % self.obs["t"],
              np.round(self.cube(tgt) - self.cube(dst) - [0, 0, 0.05], 3))
        # ---- release
        for cl, n in self.release_seq:
            self.closure = cl
            yield from self.hold(n)
        yield from self.hold(self.delay)
        # go up, and a little away from the thumb side so the thumb does not snag
        P, M = self.fk(self.q_plan)
        yield from self.move(P + np.array([0, 0, 0.05]) - 0.012 * Rp[:, 0], Rp, speed=0.1, settle=False)
        P, M = self.fk(self.q_plan)
        yield from self.move(P + np.array([0, 0, 0.04]), Rp, speed=0.2)
        yield from self.hold(10)
        e = self.cube(tgt) - self.cube(dst)
        ok = np.linalg.norm(e[:2]) < 0.02 and abs(e[2] - 0.05) < 0.01
        print("t=%.2f result" % self.obs["t"], ok, np.round(e, 3))
        return ok
