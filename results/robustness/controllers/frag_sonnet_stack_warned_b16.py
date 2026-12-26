
import numpy as np
import mujoco

OPEN_T = np.array([0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0])
YAW_PREF = -0.3
SH = np.deg2rad(8.0)


def hand_targets(c):
    a = min(c / 0.5, 1.0)
    b = max(c - 0.5, 0.0) / 0.5
    return np.array([0.0, 0.25 - 0.75 * b, -0.4 * b,
                     min(c * 3.0, 1.5) if c < 0.5 else 1.5, min(c * 0.8, 0.4),
                     min(c * 3.0, 1.5) if c < 0.5 else 1.5, min(c * 0.8, 0.4)])


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def grasp_R(yaw):
    """Palm down, fingers along heading `yaw`: columns are site x, y, z."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.lo = np.array(robot.arm_lower, float)
        self.hi = np.array(robot.arm_upper, float)
        self.home = np.array(robot.home_arm, float)
        self.target = task["target"]
        self.dest = task["destination"]
        self.h = robot.block_half_size
        self.table = robot.table_height
        self.offset = np.zeros(7)      # sensor reading minus true angle
        self.offset_known = False
        self.bias = np.zeros(7)        # servo sag compensation
        self.stuck = np.zeros(7, bool)
        self.limp = {"thumb": False, "index": False, "middle": False}
        self.cmd = None                # last commanded arm target (sensor frame)
        self.q_des = None              # desired true joint angles
        self.clo = 0.0                 # last commanded closure
        self.clo_goal = 0.0
        self.obs = None
        self.hist = []
        self.gen = None
        self.log_on = True
        self.rest = np.array([0.2, -0.5, 0.0, 0.4, 0.0, 0.0, 0.0])
        self.roll_max = -0.2
        self.q0 = None

    def log(self, *a):
        if self.log_on:
            print("t=%.2f" % self.obs["t"], *a)

    # ---------------------------------------------------------------- basics
    def act(self, obs):
        self.obs = obs
        self.hist.append({c: np.array(b["pos"], float) for c, b in obs["blocks"].items()})
        del self.hist[:-8]
        try:
            if self.gen is None:
                self.start()
                self.gen = self.script()
            return next(self.gen)
        except Exception as e:  # never crash: hold still
            if not isinstance(e, StopIteration):
                print("error", repr(e))
            self.gen = self.script()
            cmd = self.cmd if self.cmd is not None else np.array(obs["arm_target"], float)
            return np.r_[cmd, self.clo]

    def start(self):
        obs = self.obs
        q = np.array(obs["qpos"][:7], float)
        at = np.array(obs["arm_target"], float)
        diff = 0.5 * (q + at) - self.home
        off = np.where(np.abs(diff) > 0.05, diff, 0.0)
        if np.any(off):
            self.offset = off
            self.offset_known = True
        self.q0, self.at0 = q.copy(), at.copy()
        self.cmd = at.copy()
        self.q_des = at - self.offset
        self.log("start offset", np.round(self.offset, 3))

    def out(self):
        """Action for this step: arm toward q_des, closure toward clo_goal."""
        want = np.clip(self.q_des + self.offset + self.bias, self.lo, self.hi)
        self.cmd = self.cmd + np.clip(want - self.cmd, -0.075, 0.075)
        self.clo = self.clo + float(np.clip(self.clo_goal - self.clo, -0.1, 0.1))
        return np.r_[self.cmd, self.clo]

    def fk(self, q):
        self.d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def site_now(self):
        return self.fk(np.array(self.obs["qpos"][:7]) - self.offset)

    def ik(self, q0, pos, R, iters=60):
        q = np.array(q0, float)
        dof = self.r.arm_dof_adr
        free = ~self.stuck
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        lo = self.lo - self.offset + 1e-3
        hi = self.hi - self.offset - 1e-3
        hi[1] = min(hi[1], self.roll_max)
        err = 1.0
        for _ in range(iters):
            p, Rc = self.fk(q)
            mujoco.mj_comPos(self.m, self.d)
            e = np.r_[pos - p, 0.25 * rotvec(R @ Rc.T)]
            err = float(np.linalg.norm(e))
            if err < 3e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, dof], 0.25 * jr[:, dof]]) * free
            Ji = J.T @ np.linalg.inv(J @ J.T + 4e-5 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.03 * (self.rest - q)) * free
            n = np.abs(dq).max()
            if n > 0.25:
                dq *= 0.25 / n
            q = np.where(free, np.clip(q + dq, lo, hi), q)
        return q, err

    def self_collides(self, q):
        """Would the arm touch the torso in this pose?"""
        self.d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_fwdPosition(self.m, self.d)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            a = self.m.body(self.m.geom_bodyid[c.geom1]).name
            b = self.m.body(self.m.geom_bodyid[c.geom2]).name
            if c.dist < -0.0005 and "torso" in a + b and "right" in a + b:
                return True
        return False

    def reach(self, pos, R, lift):
        """IK for a pose and the point `lift` above it: (cost, roll limit, q above)."""
        best = None
        for roll, extra in ((-0.2, 0.0), (10.0, 0.3)):
            self.roll_max = roll
            q1, e1 = self.ik(self.rest, pos + [0, 0, lift], R, 120)
            q2, e2 = self.ik(q1, pos, R, 80)
            cost = extra
            if max(e1, e2) > 0.004:
                cost += 5 + 100 * max(e1, e2)
            elif self.self_collides(q1) or self.self_collides(q2):
                cost += 4
            if best is None or cost < best[0]:
                best = (cost, roll, q1)
            if cost == 0:
                break
        return best

    def near_bin(self, p, margin):
        half = self.r.bin_inner_half_size + self.r.bin_wall_thickness + margin
        return any(abs(p[0] - x) < half and abs(p[1] - y) < half for x, y in self.r.bin_xy.values())

    def block(self, color, n=4):
        return np.mean([h[color] for h in self.hist[-n:]], axis=0)

    def yaw_of(self, color):
        return float(self.obs["blocks"][color]["yaw"])

    # ---------------------------------------------------------------- motion primitives
    def move(self, pos, R, speed=0.3, abort=None):
        """Straight Cartesian move of the grasp site. Returns False if aborted."""
        p0, R0 = self.fk(self.q_des)
        dp = pos - p0
        rv = rotvec(R @ R0.T)
        ang = np.linalg.norm(rv)
        n = max(1, int(np.ceil(max(np.linalg.norm(dp) / (speed * 0.04), ang / 0.06))))
        q = self.q_des.copy()
        path = []
        for i in range(1, n + 1):
            s = i / n
            Ri = R0
            if ang > 1e-6:
                Rm = np.zeros(9)
                quat = np.zeros(4)
                mujoco.mju_axisAngle2Quat(quat, rv / ang, ang * s)
                mujoco.mju_quat2Mat(Rm, quat)
                Ri = Rm.reshape(3, 3) @ R0
            q, err = self.ik(q, p0 + dp * s, Ri, 25 if i < n else 150)
            path.append(q.copy())
        for q in path:
            # keep the joint speed within what the robot can execute
            start = self.q_des.copy()
            k = max(1, int(np.ceil(np.abs(q - start).max() / 0.07)))
            for j in range(1, k + 1):
                self.q_des = start + (q - start) * j / k
                yield self.out()
                if abort is not None and abort():
                    self.q_des = np.array(self.obs["qpos"][:7], float) - self.offset
                    return False
        return True

    def joint_move(self, q, speed=1.6, abort=None):
        """Straight move in joint space."""
        q = np.where(self.stuck, self.q_des, q)
        start = self.q_des.copy()
        k = max(1, int(np.ceil(np.abs(q - start).max() / (speed * 0.04))))
        for j in range(1, k + 1):
            self.q_des = start + (q - start) * j / k
            yield self.out()
            if abort is not None and abort():
                self.q_des = np.array(self.obs["qpos"][:7], float) - self.offset
                return False
        return True

    def arrived(self):
        o = self.obs
        want = np.clip(self.q_des + self.offset + self.bias, self.lo, self.hi)
        return (np.abs(np.array(o["arm_target"]) - want).max() < 0.004
                and abs(o["closure"] - self.clo_goal) < 0.01)

    def settle(self, extra=2, limit=60):
        """Hold until the commands have been executed and the robot is at rest."""
        calm = 0
        since = 0
        for _ in range(limit):
            yield self.out()
            if self.arrived():
                since += 1
                v = np.abs(self.obs["qvel"][:7]).max()
                vh = np.abs(self.obs["qvel"][7:]).max()
                calm = calm + 1 if (v < 0.04 and vh < 0.25) else 0
                if calm >= extra or since >= 12:
                    return
            else:
                calm = since = 0

    def check_joints(self):
        """In free space: compensate servo sag and notice joints that do not move."""
        e = np.array(self.obs["arm_target"]) - np.array(self.obs["qpos"][:7])
        if np.abs(self.obs["qvel"][:7]).max() > 0.1:
            return False
        moved_cmd = np.abs(np.array(self.obs["arm_target"]) - self.at0)
        moved = np.abs(np.array(self.obs["qpos"][:7]) - self.q0)
        bad = (np.abs(e) > 0.12) & (moved_cmd > 0.2) & (moved < 0.04) & ~self.stuck
        if bad.any():
            self.log("stuck joints", np.where(bad)[0])
            self.stuck |= bad
            q = np.array(self.obs["qpos"][:7]) - self.offset
            self.q_des = np.where(self.stuck, q, self.q_des)
            self.bias[self.stuck] = 0
            return True
        new = np.where(self.stuck | (np.abs(e) < 0.002), 0.0, np.clip(e, -0.08, 0.08))
        self.bias = new
        return False

    # ---------------------------------------------------------------- planning
    def grasp_params(self):
        if self.limp["index"] and not self.limp["middle"]:
            return -0.008, 0.012, 0.011     # ox, up, side
        if self.limp["middle"] and not self.limp["index"]:
            return -0.008, 0.012, -0.011
        return -0.003, 0.002, 0.0

    def choose_grasp(self, color):
        cube = self.block(color)
        by = self.yaw_of(color)
        ox, up, side = self.grasp_params()
        best = None
        for k in range(-3, 4):
            yaw = wrap(by + k * np.pi / 2)
            if not -1.9 < yaw < 1.6:
                continue
            R = grasp_R(yaw)
            tgt = cube + R[:, 0] * ox + R[:, 2] * side + np.array([0, 0, up])
            rc, roll, q_up = self.reach(tgt, R, 0.09)
            cost = 0.5 * abs(yaw - YAW_PREF) + rc
            # try another side of the cube after a failed attempt from this one
            cost += 1.5 * sum(abs(wrap(yaw - b)) < 0.3 for b in getattr(self, "failed_yaws", []))
            # fingers sweep down in front of the cube; keep them off the bin walls
            for u in (0.06, 0.095):
                for w in (-0.035, 0.035):
                    if self.near_bin(cube + u * R[:, 0] + w * R[:, 2], 0.008):
                        cost += 1.0
            if self.near_bin(cube - 0.06 * R[:, 0], 0.012):
                cost += 2.0
            for other in self.obs["blocks"]:
                if other == color:
                    continue
                rel = self.block(other) - cube
                if abs(rel[2]) > 0.08:
                    continue
                u, w = float(rel @ R[:, 0]), float(rel @ R[:, 2])
                # thumb side (behind the cube) and finger side (in front of it)
                thumb = min(u + 0.098, 0.0 - u, 0.052 - abs(w))
                fing = min(u + 0.0, 0.13 - u, 0.075 - abs(w))
                cost += 100 * max(thumb, 0) + 60 * max(fing, 0)
            if best is None or cost < best[0]:
                best = (cost, yaw, R, tgt, roll, q_up)
        self.roll_max, self.q_up = best[4], best[5]
        return best[1], best[2], best[3], cube

    # ---------------------------------------------------------------- script
    def finger_test(self):
        """Close the empty hand part way and see which fingers follow."""
        self.clo_goal = 0.65
        yield from self.settle(extra=4)
        q = np.array(self.obs["qpos"][7:], float)
        err = np.abs(q - hand_targets(0.65))
        moved = np.abs(q - OPEN_T)
        self.limp["thumb"] = bool(err[1:3].max() > 0.15 and moved[1:3].max() < 0.1)
        self.limp["index"] = bool(err[3] > 0.7)
        self.limp["middle"] = bool(err[5] > 0.7)
        self.log("finger test", self.limp, np.round(q, 2))
        self.clo_goal = 0.0

    def stacked(self):
        rel = self.block(self.target, 2) - self.block(self.dest, 2)
        return abs(rel[0]) < 0.02 and abs(rel[1]) < 0.02 and abs(rel[2] - 2 * self.h) < 0.01

    def script(self):
        for _ in range(3):
            yield self.out()
        tested = getattr(self, "tested", False)
        attempts = 0
        self.regrasps = 0
        while True:
            if self.stacked():
                # make sure the hand is open and out of the way
                self.clo_goal = 0.0
                yield from self.settle()
                for _ in range(20):
                    yield self.out()
                if self.stacked():
                    p, R = self.fk(self.q_des)
                    if p[2] < self.table + 0.16:
                        yield from self.move(p + [0, 0, 0.08], R, speed=0.2)
                    for _ in range(25):
                        yield self.out()
                    continue
            # ------------------------------------------------ approach
            yaw, R, tgt, cube = self.choose_grasp(self.target)
            self.log("grasp yaw %.2f cube" % yaw, np.round(cube, 3))
            p, _ = self.fk(self.q_des)
            high = self.table + 0.145
            if p[2] < high - 0.03:
                yield from self.move(np.array([p[0], p[1], high]), R, speed=0.35)
            if not tested:
                self.clo_goal = 0.65
            else:
                self.clo_goal = 0.0
            yield from self.joint_move(self.q_up)
            if not tested:
                yield from self.finger_test()
                tested = self.tested = True
                yield from self.settle()
                yaw, R, tgt, cube = self.choose_grasp(self.target)
                yield from self.joint_move(self.q_up)
            self.clo_goal = 0.0
            yield from self.settle()
            if self.check_joints():
                continue
            if np.abs(self.bias).max() > 0.003:
                yield from self.settle()
            now = self.block(self.target)
            if np.linalg.norm(now - cube) > 0.012:
                continue
            # ------------------------------------------------ descend
            def disturbed():
                o = self.obs
                e = np.array(o["arm_target"]) - np.array(o["qpos"][:7]) - 0.04 * np.array(o["qvel"][:7])
                e[self.stuck] = 0
                return (np.abs(e - self.bias).max() > 0.035
                        or np.linalg.norm(self.obs["blocks"][self.target]["pos"] - cube) > 0.03)

            ok = yield from self.move(tgt + [0, 0, 0.035], R, speed=0.22, abort=disturbed)
            if ok:
                ok = yield from self.move(tgt, R, speed=0.1, abort=disturbed)
            contact = False
            if ok:
                yield from self.settle()
                e = np.array(self.obs["arm_target"]) - np.array(self.obs["qpos"][:7]) - self.bias
                e[self.stuck] = 0
                contact = np.abs(e).max() > 0.012
                p, _ = self.site_now()
                self.log("at grasp; site err", np.round(p - tgt, 3), "defl %.3f" % np.abs(e).max())
            else:
                contact = True
                self.log("descent disturbed")
            # ------------------------------------------------ grasp
            if ok:
                self.clo_goal = 1.0
                yield from self.settle(extra=4)
                p, _ = self.fk(self.q_des)
                yield from self.move(p + [0, 0, 0.035], R, speed=0.15)
                yield from self.move(np.array([p[0], p[1], self.table + 0.15]), R, speed=0.3)
                yield from self.settle()
            held = self.holding()
            if not held:
                attempts += 1
                self.log("grasp failed", attempts, "contact", contact)
                self.failed_yaws = getattr(self, "failed_yaws", []) + [yaw]
                self.clo_goal = 0.0
                p, _ = self.fk(self.q_des)
                yield from self.move(np.array([p[0], p[1], self.table + 0.16]), R, speed=0.25)
                yield from self.settle()
                if not self.offset_known:
                    self.next_hypothesis(attempts, contact)
                continue
            rel = self.rel_cube()
            self.log("holding", self.target, np.round(rel, 3))
            if (rel[0] > 0.022 or abs(rel[2]) > 0.03) and self.regrasps < 2:
                # a crooked grip can snag on release: put it back and take it again
                self.regrasps += 1
                self.log("bad grip, regrasp")
                p, _ = self.fk(self.q_des)
                z = tgt[2] + 0.003
                yield from self.move(np.array([p[0], p[1], z]), R, speed=0.15)
                yield from self.release(R)
                continue
            yield from self.place(yaw, R)

    def release(self, R):
        while self.clo_goal > 0.0:
            # slowly: fingers that spring open can flick the cube away
            self.clo_goal = max(self.clo_goal - 0.025, 0.0)
            yield self.out()
        yield from self.settle(extra=5)
        p, _ = self.fk(self.q_des)
        # draw the open thumb back off the cube before going up
        p = p - 0.022 * R[:, 0] + [0, 0, 0.004]
        yield from self.move(p, R, speed=0.06)
        yield from self.settle()
        yield from self.move(p + [0, 0, 0.09], R, speed=0.15)

    def next_hypothesis(self, attempts, contact):
        # the shoulder-pitch sensor may be off by 8 degrees either way
        if attempts < 2:
            return
        first = -SH if contact else SH
        seq = [first, -first, 0.0]
        new = np.zeros(7)
        new[0] = seq[(attempts - 2) % 3]
        true_q = self.q_des
        sensor_q = true_q + self.offset
        self.offset = new
        self.q_des = sensor_q - new
        self.log("try shoulder offset %.3f" % new[0])

    def holding(self):
        cube = self.block(self.target, 3)
        p, _ = self.site_now()
        return cube[2] > self.table + 0.065 and np.linalg.norm(cube - p) < 0.09

    def rel_cube(self):
        p, R = self.site_now()
        return R.T @ (self.block(self.target, 3) - p)

    def place(self, yaw, R):
        dest0 = self.block(self.dest)
        rel = self.rel_cube()
        goal = dest0 + [0, 0, 2 * self.h]
        # choose the placement heading: keep the grasp heading if it is reachable
        chosen = None
        for k in (0, 1, -1, 2, -2):
            R2 = rot_z(k * np.pi / 4) @ R
            site = goal - R2 @ rel
            cost, roll, q_up = self.reach(site, R2, 0.07)
            cost += 0.1 * abs(k)
            if chosen is None or cost < chosen[0]:
                chosen = (cost, R2, roll, q_up)
            if cost < 0.35:
                break
        _, R2, self.roll_max, q_up = chosen
        site = goal - R2 @ rel
        high_z = self.table + 0.16
        lost = lambda: np.linalg.norm(
            self.obs["blocks"][self.target]["pos"] - self.site_now()[0]) > 0.11
        ok = yield from self.joint_move(q_up, speed=1.0, abort=lost)
        if ok:
            ok = yield from self.move(site + [0, 0, 0.035], R2, speed=0.2, abort=lost)
        if not ok:
            self.log("lost the cube on the way")
            return
        # ---- servo on the observed cube above the destination
        for it in range(4):
            yield from self.settle()
            if not self.holding():
                self.log("lost the cube")
                return
            dest = self.block(self.dest)
            goal = dest + [0, 0, 2 * self.h + 0.035]
            err = self.block(self.target) - goal
            self.log("pre-place err", np.round(err, 4))
            if np.linalg.norm(err[:2]) < 0.005 and abs(err[2]) < 0.012:
                break
            site = site - np.clip(err, -0.08, 0.08)
            yield from self.move(site + [0, 0, 0.035], R2, speed=0.12)
        # ---- lower until it rests
        site = site - np.array([0, 0, float(np.clip(err[2], -0.012, 0.012))])
        touch = lambda: (self.obs["blocks"][self.target]["pos"][2]
                         - self.obs["blocks"][self.dest]["pos"][2]) < 2 * self.h - 0.002
        yield from self.move(site, R2, speed=0.08, abort=touch)
        for it in range(3):
            yield from self.settle()
            dest = self.block(self.dest)
            err = self.block(self.target) - (dest + [0, 0, 2 * self.h])
            self.log("place err", np.round(err, 4))
            p, _ = self.fk(self.q_des)
            if np.linalg.norm(err[:2]) > 0.009:
                # lift clear, shift, lower again
                up = p + [0, 0, 0.02]
                yield from self.move(up, R2, speed=0.08)
                up = up - np.r_[err[:2], 0]
                yield from self.move(up, R2, speed=0.08)
                yield from self.move(up - [0, 0, 0.02 + max(min(err[2], 0.012), -0.005)], R2,
                                     speed=0.06, abort=touch)
            elif err[2] > 0.004:
                yield from self.move(p - [0, 0, min(err[2], 0.02)], R2, speed=0.06, abort=touch)
            else:
                break
        yield from self.release(R2)
        for _ in range(20):
            yield self.out()
        self.log("after release rel", np.round(self.block(self.target) - self.block(self.dest), 3))
