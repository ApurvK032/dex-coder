"""Scripted pick-and-place for the G1 right arm + Dex3 hand, with fault handling.

* Palm-down pinch grasp aligned with the cube faces (fingers vs. thumb).
* All motions are straight Cartesian lines solved by damped-least-squares IK.
* Every phase transition waits on *observed* state, so action latency is harmless.
* Sensor offsets are read off at t=0 (the arm starts at the known home pose).
* A limp finger is detected by a small test curl and the grasp is shifted to the
  other finger. Grasp and placement are verified from the cube pose and retried.
"""
import numpy as np
import mujoco

DOWN = np.array([0.0, 0.0, -1.0])
PARAMS = dict(
    ox=0.000,          # cube centre in grasp-site frame: along the fingers
    oy=0.008,          # ... out of the palm (palm faces down)
    oz=0.000,          # ... toward the index finger
    limp_oz=0.014,     # shift toward the working finger if one is limp
    limp_ox=0.006,     # ... and along the fingers
    limp_close=0.75,   # ... and how far the thumb closes against one finger
    z_above=0.105,     # pre-grasp height above the cube centre
    z_carry=0.930,     # site height while carrying
    z_release=0.855,   # cube-centre height at release
    close_rate=1.4,
    pre_close=0.33,    # finger curl while descending onto the cube
)


def site_rot(yaw):
    """Palm-down orientation with the fingers pointing along `yaw`."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = DOWN
    return np.column_stack([x, y, np.cross(x, y)])


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def expmap(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, v / a, a)
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Controller:
    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = self.m.qpos0
        self.sid = self.m.site(robot.grasp_site).id
        self.adr = np.array(robot.arm_qpos_adr)
        self.dof = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower, float)
        self.hi = np.array(robot.arm_upper, float)
        self.home = np.array(robot.home_arm, float)
        self.table = robot.table_height
        self.p = dict(PARAMS)
        self.gen = None
        self.obs = None
        self.delta = np.zeros(7)   # true joint angle = measured + delta
        self.q = self.home.copy()  # commanded arm pose, in TRUE joint angles
        self.closure = 0.0
        self.index_limp = False
        self.middle_limp = False
        self.yaw = 0.0
        self.verbose = True

    # ------------------------------------------------------------------ basics
    def act(self, obs):
        self.obs = obs
        if self.gen is None:
            d = self.home - np.asarray(obs["qpos"][:7], float)
            self.delta = np.where(np.abs(d) > 0.02, d, 0.0)
            if np.any(self.delta):
                self.log("joint sensor offset detected", np.round(self.delta, 3))
            self.gen = self.plan()
        try:
            return next(self.gen)
        except StopIteration:
            self.gen = self.idle()
            return next(self.gen)

    def log(self, *a):
        if self.verbose:
            t = self.obs["t"] if self.obs is not None else 0.0
            print(f"[{t:5.2f}]", *a)

    def action(self):
        a = np.zeros(8)
        a[:7] = np.clip(self.q - self.delta, self.lo, self.hi)
        a[7] = self.closure
        return a

    def fk(self, q):
        self.d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return (self.d.site_xpos[self.sid].copy(),
                self.d.site_xmat[self.sid].reshape(3, 3).copy())

    def true_q(self):
        return np.asarray(self.obs["qpos"][:7], float) + self.delta

    def site(self):
        """Measured grasp-site pose, corrected for sensor offsets."""
        return self.fk(self.true_q())

    def cube(self, color=None):
        return np.array(self.obs["blocks"][color or self.task["target"]]["pos"], float)

    def cube_yaw(self, color):
        """Heading of the most horizontal cube face normal (works on any face)."""
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, np.asarray(self.obs["blocks"][color]["quat"], float))
        M = m.reshape(3, 3)
        k = int(np.argmin(np.abs(M[2])))
        return float(np.arctan2(M[1, k], M[0, k]))

    # ---------------------------------------------------------------------- IK
    def ik(self, pos, R, q0, iters=60):
        q = q0.copy()
        lo = np.maximum(self.lo + self.delta, self.lo)
        hi = np.minimum(self.hi + self.delta, self.hi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        W = 0.3
        for _ in range(iters):
            p, Rc = self.fk(q)
            err = np.concatenate([pos - p, W * rotvec(R @ Rc.T)])
            push = np.zeros(7)        # keep the elbow away from the torso
            push[1] = -max(0.0, q[1] + 0.30)
            if np.linalg.norm(err) < 2e-4 and push[1] > -0.02:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dof], W * jr[:, self.dof]])
            free = np.ones(7)
            for _k in range(3):    # drop joints that sit on a limit
                Jf = J * free
                JJ = Jf.T @ np.linalg.inv(Jf @ Jf.T + 1e-4 * np.eye(6))
                dq = JJ @ err
                dq += free * ((np.eye(7) - JJ @ Jf) @ (0.05 * (self.home - q) + 0.5 * push))
                blocked = ((q <= lo + 1e-6) & (dq < 0)) | ((q >= hi - 1e-6) & (dq > 0))
                if not np.any(blocked & (free > 0)):
                    break
                free[blocked] = 0.0
            n = np.max(np.abs(dq))
            if n > 0.3:
                dq *= 0.3 / n
            q = np.clip(q + dq, lo, hi)
        p, Rc = self.fk(q)
        return q, np.linalg.norm(pos - p), np.linalg.norm(rotvec(R @ Rc.T))

    def self_hit(self, q):
        """Would the arm touch the body in pose q?"""
        self.d.qpos[self.adr] = q
        mujoco.mj_forward(self.m, self.d)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            a = self.m.body(self.m.geom_bodyid[c.geom1]).name
            b = self.m.body(self.m.geom_bodyid[c.geom2]).name
            for u, v in ((a, b), (b, a)):
                if u.startswith("right_") and ("torso" in v or "pelvis" in v or "waist" in v or "hip" in v):
                    return True
        return False

    def path_cost(self, q0, pos, R, n=8):
        """IK trouble along the straight line from pose q0 to (pos, R)."""
        p0, R0 = self.fk(q0)
        w = rotvec(R @ R0.T)
        q = q0.copy()
        worst_p = worst_r = 0.0
        for i in range(1, n + 1):
            s = i / n
            q, ep, er = self.ik(p0 + s * (pos - p0), expmap(s * w) @ R0, q, iters=14)
            worst_p, worst_r = max(worst_p, ep), max(worst_r, er)
        q, ep, er = self.ik(pos, R, q, iters=30)
        return 60 * worst_p + 2 * worst_r + 200 * ep + 8 * er, q

    # ---------------------------------------------------------------- motions
    def move(self, pos, R, speed=0.30, wspeed=1.8, settle=True, tol=0.012):
        """Straight-line Cartesian motion from the commanded pose to (pos, R)."""
        p0, R0 = self.fk(self.q)
        w = rotvec(R @ R0.T)
        T = max(np.linalg.norm(pos - p0) / speed, np.linalg.norm(w) / wspeed, 0.2)
        for _ in range(4):
            n = max(int(np.ceil(T / self.robot.control_dt)), 2)
            path = []
            q = self.q.copy()
            for i in range(1, n + 1):
                s = i / n
                s = 0.4 * s + 0.6 * (s * s * (3 - 2 * s))  # ease in/out
                q, _, _ = self.ik(p0 + s * (pos - p0), expmap(s * w) @ R0, q, iters=14)
                path.append(q)
            step = np.max(np.abs(np.diff(np.vstack([self.q, *path]), axis=0)))
            if step <= 0.07:
                break
            T *= min(step / 0.065, 2.0)
        q, _, _ = self.ik(pos, R, path[-1], iters=30)
        path.append(q)
        for q in path:
            dq = q - self.q
            while np.max(np.abs(dq)) > 0.075:
                self.q = self.q + dq * 0.075 / np.max(np.abs(dq))
                yield self.action()
                dq = q - self.q
            self.q = q
            yield self.action()
        if settle:
            yield from self.settle(tol)

    def settle(self, tol=0.012, max_s=1.5):
        """Hold the command until the measured arm has arrived."""
        t0 = self.obs["t"]
        goal = np.clip(self.q - self.delta, self.lo, self.hi)
        while True:
            yield self.action()
            o = self.obs
            if (np.max(np.abs(np.asarray(o["arm_target"]) - goal)) < 1e-3
                    and np.max(np.abs(np.asarray(o["qpos"][:7]) - goal)) < tol
                    and np.max(np.abs(o["qvel"][:7])) < 0.12):
                return
            if o["t"] - t0 > max_s:
                return

    def set_closure(self, target, rate, max_s=2.0, hold=0.2):
        """Ramp closure (per second) and wait until the hand has carried it out."""
        step = rate * self.robot.control_dt
        while abs(self.closure - target) > 1e-9:
            self.closure += float(np.clip(target - self.closure, -step, step))
            yield self.action()
        t0 = self.obs["t"]
        while abs(self.obs["closure"] - target) > 0.02 and self.obs["t"] - t0 < max_s:
            yield self.action()
        yield from self.wait(hold)

    def wait(self, s):
        for _ in range(int(round(s / self.robot.control_dt))):
            yield self.action()

    def idle(self):
        while True:
            yield self.action()

    # ---------------------------------------------------------------- planning
    def grasp_site_for(self, cube, R):
        oz, ox = self.p["oz"], self.p["ox"]
        if self.index_limp or self.middle_limp:
            ox = self.p["limp_ox"]
        if self.index_limp:
            oz = -self.p["limp_oz"]
        elif self.middle_limp:
            oz = self.p["limp_oz"]
        return cube - R @ np.array([ox, self.p["oy"], oz])

    def yaw_candidates(self, color):
        """Rank the four face-aligned grasp directions by clearance and reachability."""
        cube = self.cube(color)
        yaw0 = self.cube_yaw(color)
        others = [self.cube(c) for c in self.obs["blocks"] if c != color]
        out = []
        for k in range(4):
            yaw = wrap(yaw0 + k * np.pi / 2)
            R = site_rot(yaw)
            x, z = R[:, 0], R[:, 2]
            cost = 0.0
            for o in others:
                r = o - cube
                if abs(r[2]) > 0.08:
                    continue
                a, b = float(r @ x), float(r @ z)
                lat = max(0.0, 1.0 - max(0.0, abs(b) - 0.045) / 0.03)
                if 0 < a < 0.135:      # fingers sweep in from +x
                    cost += 100 * (0.135 - a) * lat
                if -0.10 < a < 0:      # thumb (narrow) comes down at -x
                    cost += 160 * (0.10 + a) * max(0.0, 1.0 - max(0.0, abs(b) - 0.045) / 0.018)
            half_out = self.robot.bin_inner_half_size + self.robot.bin_wall_thickness
            for a, weight in ((0.065, 2.5), (0.08, 2.0), (0.095, 1.0)):
                # would the fingers, sweeping down beyond the cube, hit a bin wall?
                for b in (-0.04, 0.0, 0.04):
                    pt = cube[:2] + a * x[:2] + b * z[:2]
                    if any(np.max(np.abs(pt - np.array(c))) < half_out for c in self.robot.bin_xy.values()):
                        cost += weight
                        break
            site = self.grasp_site_for(cube, R)
            above = site + [0, 0, self.p["z_above"]]
            pc, q_above = self.path_cost(self.q, above, R, n=5)
            q, ep, er = self.ik(site, R, q_above, iters=40)
            cost += pc + 200 * ep + 8 * er
            cost += 3.0 * self.self_hit(q) + 2.0 * self.self_hit(q_above)
            margin = np.min(np.minimum(q - self.lo, self.hi - q))
            cost += max(0.0, 0.2 - margin) * 3
            cost += 0.25 * np.linalg.norm(q - self.home)
            cost += 0.3 * abs(wrap(yaw + 0.2))
            out.append((cost, yaw))
        out.sort()
        return out

    def check_fingers(self):
        h = np.asarray(self.obs["qpos"][7:], float)
        index, middle = h[3] + h[4], h[5] + h[6]
        c = min(self.obs["closure"], 0.5)
        if c > 0.12:
            exp = c * 3.8
            if index < 0.25 * exp and middle > 0.6 * exp and not self.index_limp:
                self.index_limp = True
                self.log("index finger is limp")
            if middle < 0.25 * exp and index > 0.6 * exp and not self.middle_limp:
                self.middle_limp = True
                self.log("middle finger is limp")

    def holding(self, color):
        p, _ = self.site()
        c = self.cube(color)
        return np.linalg.norm(c - p) < 0.055 and c[2] > self.table + 0.045

    def clear_up(self):
        """Lift the hand straight to a safe height."""
        p, R = self.fk(self.q)
        if p[2] < 0.93:
            yield from self.move(np.array([p[0], p[1], 0.94]), R, settle=False)

    def pick(self, color, attempt):
        """Grasp `color`; returns True if it was lifted."""
        cands = self.yaw_candidates(color)
        idx = 0
        if attempt >= 2 and cands[1][0] < cands[0][0] + 2.0:
            idx = attempt % 2
        yaw = cands[idx][1]
        R = site_rot(yaw)
        cube = self.cube(color)
        above = self.grasp_site_for(cube, R) + [0, 0, self.p["z_above"]]
        self.log(f"pick {color} attempt {attempt} yaw {yaw:.2f} cost {cands[idx][0]:.2f} cube {np.round(cube, 3)}")
        # test the fingers on the way with a slight curl
        self.closure = 0.2
        yield from self.move(above, R, speed=0.35, settle=False)
        yield from self.settle(0.02)
        t0 = self.obs["t"]
        while self.obs["closure"] < 0.19 and self.obs["t"] - t0 < 1.0:
            yield self.action()
        yield from self.wait(0.16)
        self.check_fingers()
        # pre-shape: a partly curled hand sweeps a smaller volume when closing
        yield from self.set_closure(self.p["pre_close"], 2.0, hold=0.0)

        cube = self.cube(color)
        site = self.grasp_site_for(cube, R)
        # small systematic corrections on later attempts
        site = site + [0.0, 0.0, [0.0, 0.0, -0.006, 0.006, -0.003][min(attempt, 4)]]
        yield from self.move(site + [0, 0, 0.05], R, speed=0.25, settle=False)
        yield from self.move(site, R, speed=0.13, tol=0.006)
        p, _ = self.site()
        self.log("at grasp: site", np.round(p, 3), "want", np.round(site, 3), "cube", np.round(self.cube(color), 3))
        close = self.p["limp_close"] if (self.index_limp or self.middle_limp) else 1.0
        yield from self.set_closure(close, self.p["close_rate"], hold=0.3)
        self.check_fingers()
        yield from self.move(np.array([site[0], site[1], self.p["z_carry"]]), R, speed=0.22)
        yield from self.wait(0.1)
        ok = self.holding(color)
        self.log("lifted" if ok else "grasp FAILED", "cube", np.round(self.cube(color), 3))
        self.yaw = yaw
        return ok

    def place_yaw(self, color, target_xy):
        """Grasp yaw at the bin: easy to reach, preferably with the cube square."""
        p, R = self.site()
        yaw_now = np.arctan2(R[1, 0], R[0, 0])
        rel = wrap(yaw_now - self.cube_yaw(color))
        cands = [(wrap(rel + k * np.pi / 2), 0.0) for k in range(4)]
        cands += [(yaw_now, 0.5), (-0.3, 0.7), (-0.8, 0.8), (0.2, 0.8)]
        best = None
        for yaw, penalty in cands:
            pos = np.array([target_xy[0], target_xy[1], self.p["z_carry"]])
            cost, q = self.path_cost(self.q, pos, site_rot(yaw))
            low = np.array([target_xy[0], target_xy[1], self.p["z_release"]])
            q2, ep, er = self.ik(low, site_rot(yaw), q, iters=30)
            cost += 3.0 * self.self_hit(q2) + 2.0 * self.self_hit(q)
            cost += penalty + 200 * ep + 8 * er
            cost += 0.3 * abs(wrap(yaw - yaw_now)) + 0.15 * np.linalg.norm(q - self.home)
            if best is None or cost < best[0]:
                best = (cost, yaw)
        self.log(f"place yaw {best[1]:.2f} cost {best[0]:.2f}")
        return best[1]

    def place(self, color, bin_name):
        """Carry the held cube into the bin. Returns False if the cube was lost."""
        bxy = np.array(self.robot.bin_xy[bin_name], float)
        R = site_rot(self.place_yaw(color, bxy))
        # expected cube offset from the site after turning to the new yaw
        p, Rm = self.site()
        off = R @ (Rm.T @ (self.cube(color) - p))
        goal = np.array([bxy[0] - off[0], bxy[1] - off[1], self.p["z_carry"]])
        yield from self.move(goal, R, speed=0.33, tol=0.02)
        if not self.holding(color):
            return False
        # servo on the cube pose, then lower
        cmd = goal.copy()
        for z_cube, iters in ((0.885, 1), (self.p["z_release"], 2)):
            for _ in range(iters):
                c = self.cube(color)
                err = np.array([bxy[0] - c[0], bxy[1] - c[1], z_cube - c[2]])
                if np.linalg.norm(err) < 0.007:
                    break
                cmd = cmd + np.clip(err, -0.08, 0.08)
                yield from self.move(cmd, R, speed=0.15, tol=0.008)
                if np.linalg.norm(self.cube(color) - self.site()[0]) > 0.065:
                    return False
        self.log("release over", bin_name, "cube", np.round(self.cube(color), 3))
        yield from self.set_closure(0.0, 4.0, hold=0.1)
        p, _ = self.fk(self.q)
        yield from self.move(p + [0, 0, 0.09], R, speed=0.2, settle=False)
        yield from self.wait(1.0)
        return True

    def in_bin(self, color, bin_name):
        c = self.cube(color)
        b = np.array(self.robot.bin_xy[bin_name])
        h = self.robot.bin_inner_half_size
        return bool(np.all(np.abs(c[:2] - b) < h) and c[2] < self.table + self.robot.bin_wall_height)

    def plan(self):
        color, dest = self.task["target"], self.task["destination"]
        attempt = 0
        while True:
            if self.in_bin(color, dest) and not self.holding_low(color):
                # success is judged once the hand is open and away
                yield from self.set_closure(0.0, 4.0, hold=0.0)
                yield from self.clear_up()
                yield from self.wait(1.5)
                if self.in_bin(color, dest):
                    yield from self.wait(1.0)
                    continue
            ok = yield from self.pick(color, attempt)
            attempt += 1
            if ok:
                done = yield from self.place(color, dest)
                if done and self.in_bin(color, dest):
                    self.log("done")
                    continue
                self.log("place ended, cube", np.round(self.cube(color), 3))
                if self.in_bin(color, dest):
                    yield from self.set_closure(0.0, 4.0, hold=0.0)
                    yield from self.clear_up()
                    continue
            # recover: open the hand and go straight up
            yield from self.set_closure(0.0, 2.5, hold=0.1)
            yield from self.clear_up()

    def holding_low(self, color):
        """True if the closed hand is still around the cube."""
        p, _ = self.site()
        return self.obs["closure"] > 0.5 and np.linalg.norm(self.cube(color) - p) < 0.04
