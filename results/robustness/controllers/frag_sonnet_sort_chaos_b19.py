"""Pick-and-place of one cube into one bin with the G1 right arm and Dex3 hand.

All planning is done in "true" joint coordinates: reported = true + self.bias.
The script is a generator that yields once per control step.
"""
import numpy as np
import mujoco

DEBUG = True
TRUNK = ("torso_link", "pelvis", "waist_yaw_link", "waist_roll_link")


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot_log(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def grasp_mat(psi):
    """Palm down; hand x (finger direction) at heading psi."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.qadr = np.array(robot.arm_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.lo = np.array(robot.arm_lower, dtype=float)
        self.hi = np.array(robot.arm_upper, dtype=float)
        self.home = np.array(robot.home_arm, dtype=float)
        # keep a few mm of clearance from cubes and bin walls when checking poses
        for g in range(self.m.ngeom):
            name = self.m.body(self.m.geom_bodyid[g]).name
            if name.startswith("block_") or name.startswith("bin_"):
                self.m.geom_margin[g] = 0.006
        self.bias = np.zeros(7)
        self.cmd = None          # commanded arm target, true frame
        self.trim = np.zeros(7)  # correction for steady-state tracking error
        self.closure = 0.0
        self.limp = None         # None, "index" or "middle"
        self.zadj = 0.0          # aim this much lower after a failed grasp
        self.gen = None
        self.obs = None

    # ------------------------------------------------------------ basics
    def log(self, *a):
        if DEBUG:
            print(f"[{self.obs['t']:.2f}]", *a)

    def act(self, obs):
        self.obs = obs
        if self.gen is None:
            # The arm always starts at home_arm: any difference is a sensor offset.
            diff = np.array(obs["qpos"][:7]) - self.home
            self.bias = np.where(np.abs(diff) > 0.045, diff, 0.0)
            self.cmd = np.array(obs["arm_target"]) - self.bias
            # targets are clipped to the joint limits in the sensor's frame
            self.lo = np.maximum(self.lo, self.lo - self.bias)
            self.hi = np.minimum(self.hi, self.hi - self.bias)
            if np.any(self.bias):
                self.log("sensor bias", np.round(self.bias, 3))
            self.gen = self.script()
        try:
            next(self.gen)
        except StopIteration:
            self.gen = self.idle()
        except Exception as e:  # never crash: start over from the current state
            self.log("error", repr(e))
            self.gen = self.script()
        return np.r_[self.cmd + self.trim + self.bias, self.closure]

    def idle(self):
        while True:
            yield

    def q_meas(self):
        return np.array(self.obs["qpos"][:7]) - self.bias

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def block(self, c):
        return np.array(self.obs["blocks"][c]["pos"], dtype=float)

    # ------------------------------------------------------------ inverse kinematics
    def ik(self, pos, R, q0, iters=60):
        q = np.clip(q0.copy(), self.lo, self.hi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        pref = self.home.copy()
        pref[1] = -0.6  # elbow out, clear of the torso
        wt = np.full(7, 0.04)
        wt[1] = 0.15
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = rot_log(R @ Rc.T)
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dadr], 0.3 * jr[:, self.dadr]])
            e = np.r_[ep, 0.3 * er]
            lam = 1e-4 + 0.02 * float(e @ e)
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            dq += (np.eye(7) - np.linalg.pinv(J, rcond=1e-3) @ J) @ (wt * (pref - q))
            n = np.max(np.abs(dq))
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, self.lo + 0.01, self.hi - 0.01)
        p, Rc = self.fk(q)
        return q, np.linalg.norm(pos - p), np.linalg.norm(rot_log(R @ Rc.T))

    def clearance(self, color, q, closure):
        """Penalty for the hand or arm (nearly) touching the trunk, a bin, the table or another cube."""
        f = min(closure, 0.5)
        t = max(closure - 0.5, 0.0)
        hand = [0.0, 0.25 - 1.5 * t, -0.8 * t, 3 * f, 0.8 * f, 3 * f, 0.8 * f]
        if self.limp == "index":
            hand[3] = hand[4] = 0.0
        elif self.limp == "middle":
            hand[5] = hand[6] = 0.0
        self.d.qpos[:] = self.obs["kin"].qpos
        self.d.qpos[self.qadr] = q
        self.d.qpos[self.hadr] = hand
        mujoco.mj_forward(self.m, self.d)
        hit = {}
        for k in range(self.d.ncon):
            con = self.d.contact[k]
            names = [self.m.body(self.m.geom_bodyid[g]).name for g in con.geom]
            arm = [n.startswith("right_") for n in names]
            if sum(arm) != 1:
                continue
            other = names[0] if arm[1] else names[1]
            if other.startswith("block_"):
                if other != "block_" + color:
                    hit["block"] = 3.0
            elif other.startswith("bin_"):
                hit["bin"] = 2.0
            elif other == "table":
                if con.dist < -0.002:
                    hit["table"] = 1.5
            elif other in TRUNK:
                hit["trunk"] = 5.0
        return sum(hit.values())

    # ------------------------------------------------------------ motion primitives
    def move_line(self, pos, R, speed=0.25, rspeed=1.5):
        """Straight Cartesian motion of the grasp site from the commanded pose."""
        p0, R0 = self.fk(self.cmd)
        w = rot_log(R @ R0.T)
        ang = np.linalg.norm(w)
        dur = max(np.linalg.norm(pos - p0) / speed, ang / rspeed, 0.08)
        n = int(np.ceil(dur / 0.04))
        q = self.cmd.copy()
        for i in range(1, n + 1):
            s = i / n
            s = 0.5 * s + 0.5 * s * s * (3 - 2 * s)
            Ri = R0
            if ang > 1e-6:
                quat = np.zeros(4)
                mujoco.mju_axisAngle2Quat(quat, w / ang, ang * s)
                M = np.zeros(9)
                mujoco.mju_quat2Mat(M, quat)
                Ri = M.reshape(3, 3) @ R0
            q, _, _ = self.ik(p0 + (pos - p0) * s, Ri, q, iters=15)
            # respect the joint speed limit
            while np.max(np.abs(q - self.cmd)) > 0.075:
                self.cmd = self.cmd + np.clip(q - self.cmd, -0.07, 0.07)
                yield
            self.cmd = q.copy()
            yield

    def settle(self, tol=0.012, timeout=2.4, correct=True):
        """Wait until the arm has reached the command; correct a small steady tracking error."""
        t0 = self.obs["t"]
        calm = 0
        corrected = 0
        while True:
            yield
            o = self.obs
            target = self.cmd + self.trim
            arrived = np.max(np.abs(np.array(o["arm_target"]) - self.bias - target)) < 0.008
            still = np.max(np.abs(o["qvel"][:7])) < 0.12
            err = self.cmd - self.q_meas()
            calm = calm + 1 if (arrived and still) else 0
            if calm >= 2:
                if np.max(np.abs(err)) < tol:
                    return
                if correct and calm >= 4 and corrected < 4 and np.max(np.abs(err)) < 0.08:
                    # a large error means we are touching something: do not push harder
                    self.trim = np.clip(self.trim + 0.8 * err, -0.12, 0.12)
                    corrected += 1
                    calm = 0
            if o["t"] - t0 > timeout:
                self.log("settle timeout err", np.round(err, 3))
                return

    def set_closure(self, c, speed=1.5):
        start = self.closure
        n = max(1, int(np.ceil(abs(c - start) / (speed * 0.04))))
        for i in range(1, n + 1):
            self.closure = start + (c - start) * i / n
            yield
        # wait until the hand has been told (late commands)
        for _ in range(25):
            if abs(self.obs["closure"] - c) < 0.02:
                break
            yield

    def wait(self, sec):
        for _ in range(int(round(sec / 0.04))):
            yield

    def look(self, color, n=4):
        """Average the cube pose over a few frames (result in self.seen)."""
        pos, ang = [], []
        for _ in range(n):
            pos.append(self.block(color))
            ang.append(np.exp(4j * self.obs["blocks"][color]["yaw"]))
            yield
        self.seen = (np.mean(pos, axis=0), float(np.angle(np.mean(ang)) / 4))

    # ------------------------------------------------------------ planning
    def grasp_point(self, cube, R):
        # with one finger limp, centre the cube between the thumb and the working finger
        zoff = {"index": -0.014, "middle": 0.014, None: 0.0}[self.limp]
        return cube + np.array([0, 0, 0.012 - self.zadj]) - R[:, 2] * zoff

    def plan_grasp(self, color, variant=0):
        cube, yaw = self.seen
        cands = []
        for k in range(4):
            for off in (0.0, -0.25, 0.25):
                psi = wrap(yaw + k * np.pi / 2 + off)
                R = grasp_mat(psi)
                site = self.grasp_point(cube, R)
                qg, ep, er = self.ik(site, R, self.home, iters=100)
                qa, ep2, er2 = self.ik(site + [0, 0, 0.09], R, qg, iters=60)
                score = (ep + ep2) * 200 + (er + er2) * 5 + abs(wrap(psi - 0.55)) * 0.8 + abs(off) * 1.2
                margin = np.min(np.minimum(qg - self.lo, self.hi - qg))
                score += max(0, 0.15 - margin) * 3 + 0.1 * np.sum((qg - self.home) ** 2)
                # would the hand touch anything it should not? try two amounts of pre-curl
                best = None
                for curl in (0.22, 0.35):
                    pen = self.clearance(color, qa, curl) + self.clearance(color, qg, curl)
                    # the path the fingers sweep while closing
                    sweep = [self.clearance(color, qg, c) for c in (0.3, 0.37, 0.45) if c > curl]
                    pen += max(sweep) + (0.2 if curl > 0.3 else 0.0)
                    if best is None or pen < best[0]:
                        best = (pen, curl)
                cands.append((score + best[0], psi, R, best[1]))
        cands.sort(key=lambda t: t[0])
        return cands[variant]

    def plan_place(self, color, pos):
        best = None
        for psi in (self.psi, 0.4, 0.15, 0.65, 0.9, -0.15, -0.45):
            psi = wrap(psi)
            R = grasp_mat(psi)
            q, ep, er = self.ik(pos, R, self.home, iters=100)
            score = ep * 200 + er * 5 + abs(wrap(psi - self.psi)) * 0.15 + abs(wrap(psi - 0.45)) * 0.3
            score += self.clearance(color, q, 0.45)
            if best is None or score < best[0]:
                best = (score, psi, R, ep, er)
        return best

    # ------------------------------------------------------------ script
    def script(self):
        color = self.task["target"]
        side = self.task.get("destination") or "left"
        if self.obs["t"] < 0.2:
            yield from self.check_hand()
        attempt = 0
        while True:
            if self.in_bin(color, side):
                yield from self.retreat()
                yield from self.wait(1.0)
                if self.in_bin(color, side):
                    return
            ok = yield from self.grasp(color, attempt)
            if ok:
                ok = yield from self.place(color, side)
                if ok:
                    return
            attempt += 1
            self.log("retry", attempt)

    def check_hand(self):
        """Curl the fingers a little to see whether both of them respond."""
        self.closure = 0.3
        t0 = self.obs["t"]
        while self.obs["t"] - t0 < 1.2:
            yield
            q = self.obs["qpos"]
            if max(q[10], q[12]) > 0.4:
                break
        yield from self.wait(0.16)
        q = np.array(self.obs["qpos"])
        if q[12] - q[10] > 0.25:
            self.limp = "index"
        elif q[10] - q[12] > 0.25:
            self.limp = "middle"
        if self.limp:
            self.log("limp finger:", self.limp, np.round(q[10:14], 2))
        self.closure = 0.0

    def in_bin(self, color, side):
        b = self.block(color)
        d = np.max(np.abs(b[:2] - np.array(self.r.bin_xy[side])))
        return bool(d < self.r.bin_inner_half_size + 0.004 and b[2] < self.r.table_height + 0.065)

    def retreat(self):
        self.closure = 0.0
        p, R = self.fk(self.cmd)
        if p[2] < 0.93:
            yield from self.move_line(np.array([p[0], p[1], 0.935]), R, speed=0.25)

    def grasp(self, color, attempt):
        if attempt:
            yield from self.retreat()
            yield from self.wait(0.6)
        yield from self.look(color)
        score, psi, R, curl = self.plan_grasp(color, attempt % 3)
        cube = self.seen[0]
        site = self.grasp_point(cube, R)
        above = site + [0, 0, 0.09]
        self.log("grasp plan psi", round(float(psi), 2), "curl", curl, "score", round(float(score), 2),
                 "block", np.round(cube, 3))
        mid = np.array([above[0], above[1], max(above[2], 0.94)])
        yield from self.move_line(mid, R, speed=0.45, rspeed=2.5)
        yield from self.move_line(above, R, speed=0.3)
        yield from self.settle()
        # refresh the cube estimate right before descending
        yield from self.look(color)
        site = self.grasp_point(self.seen[0], R)
        # half-curl the fingers: shorter reach past the cube
        yield from self.set_closure(curl, speed=1.5)
        yield from self.move_line(site + [0, 0, 0.04], R, speed=0.25)
        yield from self.move_line(site, R, speed=0.12)
        yield from self.settle(tol=0.01)
        z0 = self.block(color)[2]
        yield from self.set_closure(1.0, speed=1.6)
        yield from self.wait(0.3)
        # closing against something can push a soft arm up
        rise = self.fk(self.q_meas())[0][2] - site[2]
        yield from self.move_line(np.array([site[0], site[1], max(0.935, site[2] + 0.11)]), R, speed=0.25)
        yield from self.settle(tol=0.03, timeout=1.2, correct=False)
        p, _ = self.fk(self.q_meas())
        b = self.block(color)
        held = bool(b[2] > z0 + 0.05 and np.linalg.norm(b - p) < 0.085)
        self.log("lifted; block - site", np.round(b - p, 4), "held", held)
        self.psi = psi
        if not held:
            self.zadj = float(np.clip(self.zadj + max(rise, 0.0) + 0.002, 0.0, 0.016))
        return held

    def holding(self, color):
        p, _ = self.fk(self.q_meas())
        return np.linalg.norm(self.block(color) - p) < 0.11

    def place(self, color, side):
        bin_xy = np.array(self.r.bin_xy[side])
        p, R0 = self.fk(self.q_meas())
        rel_local = R0.T @ (self.block(color) - p)
        _, psi, R, ep, er = self.plan_place(color, np.r_[bin_xy, 0.87])
        rel = R @ rel_local
        over = np.r_[bin_xy - rel[:2], 0.935]
        self.log("place psi", round(float(psi), 2), "ik err", round(float(ep), 4), round(float(er), 3))
        yield from self.move_line(over, R, speed=0.3, rspeed=1.5)
        yield from self.settle()
        if not self.holding(color):
            return False
        # correct with where the cube actually is
        yield from self.look(color, 3)
        p, _ = self.fk(self.q_meas())
        rel = self.seen[0] - p
        down = np.r_[bin_xy - rel[:2], 0.858]
        yield from self.move_line(down, R, speed=0.15)
        yield from self.settle()
        if not self.holding(color):
            return False
        yield from self.look(color, 3)
        err = bin_xy - self.seen[0][:2]
        if 0.012 < np.max(np.abs(err)) < 0.08:
            down = down + np.r_[err, 0]
            yield from self.move_line(down, R, speed=0.1)
            yield from self.settle()
        self.log("release; block", np.round(self.block(color), 3))
        yield from self.set_closure(0.0, speed=1.2)
        yield from self.wait(0.2)
        p, _ = self.fk(self.cmd)
        yield from self.move_line(p + [0, 0, 0.09], R, speed=0.2)
        yield from self.wait(1.0)
        inside = self.in_bin(color, side)
        self.log("after release block", np.round(self.block(color), 3), "inside", inside)
        return inside
