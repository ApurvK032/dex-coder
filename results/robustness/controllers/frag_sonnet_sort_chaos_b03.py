
import numpy as np
import mujoco

E0 = np.array([1.0, 0, 0, 0, 0, 0, 0])
SENSOR_STEP = np.radians(8.0)
# preferred posture used in the null space: elbow held out, away from the torso
Q_PREF = np.array([0.0, -0.8, -0.2, 0.0, 0.0, 0.0, 0.0])
W_PREF = np.array([0.0, 0.3, 0.1, 0.0, 0.1, 0.03, 0.03])


def smooth(s):
    return 0.5 * s + 0.5 * (s * s * (3 - 2 * s))


def hand_rot(th, pitch=0.0):
    """Palm-down grasp frame: x along fingers (yaw th), y (palm normal) down."""
    c, s, cp, sp = np.cos(th), np.sin(th), np.cos(pitch), np.sin(pitch)
    x = np.array([c * cp, s * cp, -sp])
    y = np.array([-c * sp, -s * sp, -cp])
    return np.column_stack([x, y, np.cross(x, y)])


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        m = robot.model
        self.m = m
        self.d = mujoco.MjData(m)
        self.sid = m.site(robot.grasp_site).id
        self.dt = robot.control_dt
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros((3, m.nv))
        self.delta = 0.0
        self.ref = np.array(robot.home_arm, float)   # commanded arm pose, in TRUE joint space
        self.closure = 0.0
        self.delay = 0
        self.limp = {"thumb": False, "index": False, "middle": False}
        self.target = task["target"]
        self.bin = np.array(robot.bin_xy[task["destination"]], float)
        self.table = robot.table_height
        self.hand_geoms = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if (name.startswith("right_hand") or name == "right_wrist_yaw_link") and (
                    m.geom_contype[g] or m.geom_conaffinity[g]):
                self.hand_geoms.append((g, name, self._geom_points(g)))
        self.torso = m.body("torso_link").id
        self.arm_bodies = set()
        for i in range(m.nbody):
            n = m.body(i).name
            if n.startswith("right_") and any(k in n for k in ("shoulder_yaw", "elbow", "wrist", "hand")):
                self.arm_bodies.add(i)
        self.failed_yaws = []
        self.gen = self.script()
        self.started = False

    # ---------------- kinematics ----------------
    def _geom_points(self, g):
        m = self.m
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            return np.array(m.mesh_vert[a:a + n], float)
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        return np.array([c + h * np.array([i, j, k]) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])

    def fk(self, q, hand=None):
        d = self.d
        d.qpos[self.r.arm_qpos_adr] = q
        if hand is not None:
            d.qpos[self.r.hand_qpos_adr] = hand
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def lowest_z(self, q, hand):
        self.fk(q, hand)
        z = 10.0
        for g, name, pts in self.hand_geoms:
            if any(self.limp[f] and f in name for f in self.limp):
                continue
            R = self.d.geom_xmat[g].reshape(3, 3)
            z = min(z, float((pts @ R[2]).min() + self.d.geom_xpos[g][2]))
        return z

    def limits(self):
        lo = np.array(self.r.arm_lower, float)
        hi = np.array(self.r.arm_upper, float)
        lo[0] = max(lo[0], lo[0] + self.delta)
        hi[0] = min(hi[0], hi[0] + self.delta)
        return lo + 1e-3, hi - 1e-3

    def ik(self, p, R, q0, iters=60, wr=0.3):
        lo, hi = self.limits()
        q = np.clip(q0, lo, hi)
        adr = self.r.arm_dof_adr
        for _ in range(iters):
            pc, Rc = self.fk(q)
            ep = p - pc
            er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
            J = np.vstack([self.jp[:, adr], wr * self.jr[:, adr]])
            e = np.r_[ep, wr * er]
            Jp = J.T @ np.linalg.inv(J @ J.T + 2e-5 * np.eye(6))
            dn = (np.eye(7) - Jp @ J) @ (W_PREF * (Q_PREF - q))
            if np.abs(ep).max() < 4e-4 and np.abs(er).max() < 0.006 and np.abs(dn).max() < 0.01:
                break
            dq = Jp @ e + dn
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, lo, hi)
        return q

    def self_collision(self, q):
        self.fk(q)
        m, d = self.m, self.d
        mujoco.mj_collision(m, d)
        for k in range(d.ncon):
            b1, b2 = (int(m.geom_bodyid[g]) for g in d.contact[k].geom)
            if d.contact[k].dist < 0.001 and ((b1 == self.torso and b2 in self.arm_bodies)
                                              or (b2 == self.torso and b1 in self.arm_bodies)):
                return True
        return False

    def ik_error(self, p, R):
        best = None
        for seed in (self.r.home_arm, self.ref):
            q = self.ik(p, R, seed, iters=150)
            pc, Rc = self.fk(q)
            err = np.linalg.norm(pc - p) + 0.05 * np.linalg.norm(Rc - R)
            if self.self_collision(q):
                err += 0.05
            if best is None or err < best[0]:
                best = (err, q)
            if err < 0.003:
                break
        return best

    # ---------------- observation helpers ----------------
    def q_meas(self):
        return self.obs["qpos"][:7] + self.delta * E0

    def hand_meas(self):
        return self.obs["qpos"][7:14]

    def site(self):
        return self.fk(self.q_meas(), self.hand_meas())

    def cube(self, name=None):
        return np.array(self.obs["blocks"][name or self.target]["pos"], float)

    def cube_yaw(self):
        return float(self.obs["blocks"][self.target]["yaw"])

    # ---------------- motion primitives ----------------
    def action(self):
        cmd = self.ref - self.delta * E0
        return np.r_[cmd, self.closure]

    def tick(self):
        self.obs = yield self.action()

    def wait(self, seconds):
        for _ in range(max(1, int(round(seconds / self.dt)))):
            yield from self.tick()

    def settle(self, tol=0.012, max_t=0.8, min_t=0.08):
        n = 0
        while True:
            yield from self.tick()
            n += 1
            err = np.abs(self.q_meas() - self.ref).max()
            vel = np.abs(self.obs["qvel"][:7]).max()
            if n * self.dt >= min_t + self.delay * self.dt and err < tol and vel < 0.08:
                return
            if n * self.dt > max_t + self.delay * self.dt:
                return

    def move_line(self, p1, R1, speed=0.3, rot_speed=2.0, stop=None):
        p0, R0 = self.fk(self.ref)
        q0 = np.zeros(4)
        q1 = np.zeros(4)
        mujoco.mju_mat2Quat(q0, R0.flatten())
        mujoco.mju_mat2Quat(q1, R1.flatten())
        v = np.zeros(3)
        mujoco.mju_subQuat(v, q1, q0)
        ang = np.linalg.norm(v)
        n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / (speed * self.dt))),
                int(np.ceil(ang / (rot_speed * self.dt))))
        for k in range(1, n + 1):
            s = smooth(k / n) if stop is None else k / n
            qq = q0.copy()
            mujoco.mju_quatIntegrate(qq, v, s)
            Rm = np.zeros(9)
            mujoco.mju_quat2Mat(Rm, qq)
            q = self.ik(p0 + (p1 - p0) * s, Rm.reshape(3, 3), self.ref, iters=25)
            step = q - self.ref
            mx = np.abs(step).max()
            if mx > 0.075:
                step *= 0.075 / mx
            self.ref = self.ref + step
            yield from self.tick()
            if stop is not None and stop():
                return True
        # finish off any remaining error
        for _ in range(10):
            q = self.ik(p1, R1, self.ref, iters=25)
            step = q - self.ref
            mx = np.abs(step).max()
            if mx < 0.006:
                break
            if mx > 0.075:
                step *= 0.075 / mx
            self.ref = self.ref + step
            yield from self.tick()
        return False

    # ---------------- diagnostics ----------------
    def startup(self, probe_p, R):
        """Move (high above the cubes) to the probe point, testing command delay and fingers."""
        self.closure = 0.65
        info = {"k": 0, "seen": None, "end": None}

        def monitor():
            info["k"] += 1
            k = info["k"]
            if info["seen"] is None and self.obs["closure"] > 0.3:
                info["seen"] = k
                self.delay = k - 1
            h = np.array(self.hand_meas())
            if info["end"] is None:
                if info["seen"] is not None and k >= info["seen"] + 9:
                    self.limp["thumb"] = bool(abs(h[2]) < 0.04)
                    self.limp["index"] = bool(abs(h[3]) < 0.4)
                    self.limp["middle"] = bool(abs(h[5]) < 0.4)
                    info["end"] = k
                    self.closure = 0.0
                elif k > 40:
                    info["end"] = k
                    self.closure = 0.0

        def run(p1, speed):
            def stop():
                monitor()
                return False
            yield from self.move_line(p1, R, speed=speed, stop=stop)

        yield from run(np.array([probe_p[0], probe_p[1], self.table + 0.22]), 0.35)
        yield from run(probe_p, 0.2)
        while info["end"] is None or info["k"] < info["end"] + self.delay + 6:
            yield from self.tick()
            monitor()
        print("delay", self.delay, "limp", self.limp)
        yield from self.settle(max_t=0.6)

    def probe(self):
        """Lower the hand onto an empty part of the table to check the shoulder sensor."""
        p, R = self.fk(self.ref)
        speed = 0.07 if self.delay > 2 else 0.11
        hist = {"n": 0, "q": None}

        def contact():
            hist["n"] += 1
            if hist["n"] < self.delay + 4:
                return False
            hand = self.hand_meas()
            zq = self.lowest_z(self.obs["qpos"][:7], hand)
            zt = self.lowest_z(self.obs["arm_target"], hand)
            # tracking error measured in the first steps of the descent (lag, sag, noise)
            base = hist.setdefault("base", [])
            if len(base) < 5:
                base.append(zq - zt)
                return False
            hist["over"] = hist.get("over", 0) + 1 if zq - zt - np.median(base) > 0.010 else 0
            if hist["over"] >= 2 or zq - zt - np.median(base) > 0.016:
                hist["q"] = self.obs["qpos"][:7].copy()
                hist["hand"] = np.array(hand)
                return True
            return False

        hit = yield from self.move_line(p - np.array([0, 0, 0.17]), R, speed=speed, stop=contact)
        good = False
        if hit:
            qc, hand = hist["q"], hist["hand"]
            ds = np.linspace(-0.3, 0.3, 601)
            zs = np.array([self.lowest_z(qc + dd * E0, hand) - self.table for dd in ds])
            i = int(np.argmin(np.abs(zs) + 1e-4 * np.abs(ds)))
            est = float(ds[i])
            delta = 0.0
            if abs(est) < 0.06:
                good = True
            elif abs(abs(est) - SENSOR_STEP) < 0.05:
                delta = float(np.sign(est) * SENSOR_STEP)
                good = True
            print("probe contact: offset estimate %.3f -> %.3f (z at contact %.3f)"
                  % (est, delta, self.lowest_z(qc, hand)))
            self.delta = delta
            self.ref = qc + delta * E0          # stop pushing
        else:
            print("probe: no contact")
        p, R = self.fk(self.ref)
        yield from self.move_line(np.array([p[0], p[1], self.table + 0.17]), R, speed=0.3)
        return good

    # ---------------- grasp planning ----------------
    def grasp_offset(self):
        """Position of the cube centre relative to the grasp site, in the hand frame."""
        off = np.array([0.008, 0.008, 0.0])
        if self.limp["index"] and not self.limp["middle"]:
            off[2] = -0.015
        if self.limp["middle"] and not self.limp["index"]:
            off[2] = 0.015
        return off

    def choose_yaw(self, c, yaw, pitches=(0.0, 0.35)):
        """Wrist yaw (aligned with a cube face) and finger pitch for grasping the cube at c."""
        others = [self.cube(n)[:2] for n in ("red", "green", "blue") if n != self.target]
        best = None
        for pitch, k in [(pt, k) for pt in pitches for k in range(-3, 4)]:
            if pitch and best is not None and best[0] < 1.0:
                break           # a level hand works, no need to tilt
            th = yaw + k * np.pi / 2
            th = (th + np.pi) % (2 * np.pi) - np.pi
            if not np.radians(-70) <= th <= np.radians(105):
                continue
            R = hand_rot(th, pitch)
            p = c - R @ self.grasp_offset()
            e1 = self.ik_error(p, R)[0]
            e2 = self.ik_error(p + np.array([0, 0, 0.09]), R)[0]
            cost = 100 * max(0, e1 - 0.003) + 40 * max(0, e2 - 0.006) + 0.5 * abs(th - np.radians(15))
            # path of the fingertips while they curl: it must not snag on a bin wall
            # or come down on another cube (which would stop the finger)
            for u0, v0 in ((0.115, -0.072), (0.105, -0.038), (0.082, -0.012), (0.055, -0.005)):
                for w0 in (-0.03, 0.03):
                    pt = p + R @ np.array([u0, v0, w0])
                    for bxy in self.r.bin_xy.values():
                        dist = np.abs(pt[:2] - np.array(bxy)).max() - (self.r.bin_inner_half_size
                                                                      + self.r.bin_wall_thickness)
                        if pt[2] < self.table + 0.09:
                            cost += 30 * max(0.0, 0.02 - dist)
                    if pt[2] < self.table + 0.064:
                        for o in others:
                            cost += 60 * max(0.0, 0.042 - float(np.linalg.norm(pt[:2] - o)))
            cost += 1.0 * sum(1 for t in self.failed_yaws if abs(t - th) < 0.1)
            x = R[:2, 0]
            z = R[:2, 2]
            for o in others:
                rel = o - c[:2]
                u, w = float(rel @ x), float(rel @ z)
                for u0, w0 in ((0.06, 0.0), (-0.055, 0.0)):
                    dist = np.hypot(u - u0, w - w0)
                    cost += 60 * max(0, 0.068 - dist)
            cost += 0.3 * pitch
            if best is None or cost < best[0]:
                best = (cost, th, pitch)
        return best[1], best[2]

    # ---------------- main script ----------------
    def script(self):
        self.obs = yield self.action()   # first call: obs received, hold pose
        self.ref = self.obs["qpos"][:7].copy()
        probe_p = np.array([0.27, -0.01, self.table + 0.13])
        R = hand_rot(np.radians(25))
        yield from self.startup(probe_p, R)
        good = yield from self.probe()
        if not good:
            yield from self.move_line(np.array([0.28, -0.05, self.table + 0.14]), R, speed=0.25)
            yield from self.settle(max_t=0.5)
            yield from self.probe()

        nudges = [(0, 0), (0.014, 0), (-0.014, 0), (0, 0.016), (0, -0.016), (0.025, 0), (-0.025, 0)]
        attempt = 0
        while True:
            if self.in_bin():
                yield from self.wait(0.4)
                continue
            ok = yield from self.grasp(nudges[attempt % len(nudges)])
            if ok:
                placed = yield from self.place()
                if placed:
                    continue
            attempt += 1
            print("retry", attempt, "at t=%.1f" % self.obs["t"])

    def in_bin(self):
        c = self.cube()
        return (np.abs(c[:2] - self.bin).max() < self.r.bin_inner_half_size
                and c[2] < self.table + self.r.bin_wall_height
                and self.closure < 0.05)

    def grasp(self, nudge):
        c = self.cube()
        near_bin = any(np.abs(c[:2] - np.array(b)).max() < 0.09 for b in self.r.bin_xy.values())
        self.closure = 0.0
        th, pitch = self.choose_yaw(c, self.cube_yaw())
        R = hand_rot(th, pitch)
        off = self.grasp_offset() + np.array([nudge[0], 0, nudge[1]])
        p = c - R @ off
        up = np.array([0, 0, 0.14 if near_bin else 0.09])
        cur, _ = self.fk(self.ref)
        hover = p + up
        # go up, over and then down, well above the other cubes
        if np.linalg.norm(cur[:2] - hover[:2]) > 0.06:
            zt = self.table + 0.16
            if cur[2] < zt - 0.03:
                yield from self.move_line(np.array([cur[0], cur[1], zt]), self.fk(self.ref)[1], speed=0.4)
            yield from self.move_line(np.array([hover[0], hover[1], zt]), R, speed=0.45)
        yield from self.move_line(hover, R, speed=0.3)
        yield from self.settle(tol=0.02, max_t=0.5)
        c = self.cube()
        p = c - R @ off
        yield from self.move_line(p, R, speed=0.16)
        yield from self.settle(tol=0.008, max_t=0.8)
        # small correction if the cube was displaced during approach
        c2 = self.cube()
        if np.linalg.norm(c2 - c) > 0.008:
            a = abs(self.cube_yaw() - th) % (np.pi / 2)
            if 0.15 < a < 1.42 or c2[2] > self.table + 0.04:
                return False
            yield from self.move_line(c2 - R @ off, R, speed=0.1)
        for k in range(1, 16):
            self.closure = k / 15
            yield from self.tick()
        yield from self.wait(0.25 + self.delay * self.dt)
        p_now, _ = self.fk(self.ref)
        z0 = self.cube()[2]
        lift = p_now.copy()
        lift[2] = self.table + 0.16
        yield from self.move_line(lift, R, speed=0.3)
        yield from self.settle(tol=0.02, max_t=0.5)
        self.grasp_yaw = th
        held = self.cube()[2] > z0 + 0.06 and np.linalg.norm(self.cube() - self.site()[0]) < 0.11
        if not held:
            self.failed_yaws.append(th)
            print("grasp failed: cube", np.round(self.cube(), 3), "site", np.round(self.site()[0], 3))
            self.closure = 0.0
            yield from self.wait(0.3 + self.delay * self.dt)
        return held

    def held(self):
        return np.linalg.norm(self.cube() - self.site()[0]) < 0.11 and self.cube()[2] > self.table + 0.045

    def cube_offset(self):
        p, R = self.site()
        return R.T @ (self.cube() - p)

    def place_yaw(self, goal, off, tried):
        """A wrist yaw with which the arm can comfortably work over the bin."""
        best = None
        for th in [self.grasp_yaw] + list(np.radians([20, 40, 0, -20, 60])):
            R = hand_rot(th)
            cost = 0.1 * abs(th - np.radians(20)) + 0.05 * abs(th - self.grasp_yaw)
            cost += 2.0 * sum(1 for t in tried if abs(t - th) < 0.15)
            # include points around the goal: room is needed for corrections
            for dp in ((0, 0, 0), (0, 0, -0.065), (0, 0.035, -0.065), (-0.03, -0.02, -0.065)):
                if best is not None and cost > best[0]:
                    break
                e = self.ik_error(goal + np.array(dp) - R @ off, R)[0]
                cost += 100 * max(0.0, e - 0.004)
            if best is None or cost < best[0]:
                best = (cost, th)
        return best[1]

    def lost(self):
        print("cube lost during transport", np.round(self.cube(), 3))
        self.closure = 0.0
        yield from self.wait(0.6 + self.delay * self.dt)

    def place(self):
        goal = np.array([self.bin[0], self.bin[1], self.table + 0.14])
        tried = []
        for attempt in range(3):
            off = self.cube_offset()
            th = self.place_yaw(goal, off, tried)
            tried.append(th)
            R = hand_rot(th)
            goal[2] = self.table + 0.14
            # do not carry the cube over the other bin: go around on the robot's side
            here = self.cube()[:2]
            seg = goal[:2] - here
            for bxy in self.r.bin_xy.values():
                other = np.array(bxy)
                if np.linalg.norm(other - self.bin) < 0.05:
                    continue
                s = float(np.clip((other - here) @ seg / max(seg @ seg, 1e-9), 0, 1))
                if np.linalg.norm(here + s * seg - other) < 0.14:
                    via = np.array([0.27, 0.5 * (here[1] + goal[1]), goal[2]])
                    yield from self.move_line(via - R @ off, R, speed=0.4, rot_speed=1.8)
            yield from self.move_line(goal - R @ off, R, speed=0.4, rot_speed=1.8)
            yield from self.settle(tol=0.015, max_t=0.6)
            for z in (0.14, 0.072):
                goal[2] = self.table + z
                last = None
                for _ in range(3):
                    if not self.held():
                        yield from self.lost()
                        return False
                    err = goal - self.cube()
                    size = np.linalg.norm(err)
                    if last is not None and size > last[0] + 0.012:
                        # the correction made things worse (arm blocked): undo it
                        self.ref = last[1]
                        yield from self.settle(tol=0.02, max_t=0.6)
                        break
                    if np.abs(err[:2]).max() < 0.012 and abs(err[2]) < 0.015:
                        break
                    last = (size, self.ref.copy())
                    cur, _ = self.fk(self.ref)
                    # correct the commanded pose by the observed cube error
                    yield from self.move_line(cur + np.clip(err, -0.15, 0.15), R, speed=0.15)
                    yield from self.settle(tol=0.012, max_t=0.6)
            if not self.held():
                yield from self.lost()
                return False
            miss = np.abs(self.cube()[:2] - self.bin).max()
            if miss < 0.04 or attempt == 2 or self.obs["t"] > self.r.time_limit_s - 6:
                break
            print("not over the bin (%.3f), trying another wrist angle" % miss)
            cur, _ = self.fk(self.ref)
            yield from self.move_line(np.array([cur[0], cur[1], max(cur[2], self.table + 0.16)]), R, speed=0.25)
        # release
        for k in range(14, -1, -1):
            self.closure = k / 15
            yield from self.tick()
        yield from self.wait(0.2 + self.delay * self.dt)
        cur, _ = self.fk(self.ref)
        up = cur + np.array([0, 0, 0.09])
        yield from self.move_line(up, R, speed=0.2)
        yield from self.wait(0.8)
        return self.in_bin()

    def act(self, obs):
        if not self.started:
            self.started = True
            self.obs = obs
            next(self.gen)
        return self.gen.send(obs)
