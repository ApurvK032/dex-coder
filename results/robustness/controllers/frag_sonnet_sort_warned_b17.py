"""Pick-and-place controller for the G1 right arm with fault tolerance.

1. Finger check (close/open while approaching) -> detects limp fingers.
2. Table probe: touch the table with the thumb, solve for a shoulder-pitch sensor offset.
3. Top-down grasp (shifted toward the healthy finger if one is limp), verify, carry with
   feedback on the observed cube position, release, retreat. Retries on any failure.
All phase changes wait on measured feedback, so command latency is tolerated.
"""
import numpy as np
import mujoco

R_TOP = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])  # fingers +x, palm down, site z left
OFFSET_8DEG = np.deg2rad(8.0)


IK_SEEDS = [np.array(v, float) for v in (
    (-0.75, 0.3, -0.3, 0.6, -1.9, 0.0, 0.2), (-0.9, -0.4, -0.4, 1.0, -1.5, 0.0, 0.0),
    (-1.0, -0.65, 0.5, 0.8, -0.4, 0.5, -0.1), (-0.74, -0.14, 0.18, 0.37, -1.25, -0.07, 0.29),
    (-0.95, -0.45, 0.55, 0.73, -0.75, -0.51, 0.02))]


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def rot_log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if ang < 1e-6:
        return v / 2
    return v * ang / (2 * np.sin(ang) + 1e-12)


def rot_exp(w):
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
        self.lo, self.hi = np.array(robot.arm_lower), np.array(robot.arm_upper)
        self.table = robot.table_height
        self.hand_pts = self._hand_points()
        self.arm_bodies, self.body_bodies = set(), set()
        for i in range(self.m.nbody):
            n = self.m.body(i).name
            if n.startswith("right_") and any(k in n for k in ("shoulder", "elbow", "wrist", "hand")):
                self.arm_bodies.add(i)
            elif not (n == "world" or n.startswith(("table", "bin", "block", "left_shoulder", "left_elbow",
                                                    "left_wrist", "left_hand"))):
                self.body_bodies.add(i)
        self.delta = 0.0          # shoulder pitch: reported = true + delta
        self.cmd = np.array(robot.home_arm, float)   # commanded arm pose, TRUE coordinates
        self.closure = 0.0
        self.limp = {"thumb": False, "index": False, "middle": False}
        self.obs = None
        self.gen = None
        self.verbose = True
        self.fingers_checked = False

    # ------------------------------------------------------------------ interface
    def act(self, obs):
        self.obs = obs
        if self.gen is None:
            self.cmd = np.array(obs["arm_target"], float)
            self.gen = self._policy()
        try:
            return next(self.gen)
        except Exception as ex:          # never crash: restart at the grasping stage
            self.log("recovering from", repr(ex))
            self.gen = self._policy(calibrate=False)
            try:
                return next(self.gen)
            except Exception:
                self.gen = None
                return self._action()

    def _action(self):
        a = self.cmd.copy()
        a[0] += self.delta
        return np.r_[a, self.closure]

    def _idle(self):
        while True:
            yield self._action()

    def log(self, *a):
        if self.verbose:
            print(f"t={self.obs['t']:.2f}", *a)

    # ------------------------------------------------------------------ kinematics
    def true_q(self):
        q = np.array(self.obs["qpos"][:7], float)
        q[0] -= self.delta
        return q

    def fk(self, q, handq=None):
        self.d.qpos[self.adr] = q
        if handq is not None:
            self.d.qpos[self.hadr] = handq
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=60, w=0.3):
        q = q0.copy()
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        rest = np.array(self.r.home_arm)
        for _ in range(iters):
            pc, Rc = self.fk(q)
            er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            e = np.r_[p - pc, w * er]
            if np.linalg.norm(e) < 2e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dof], w * jr[:, self.dof]])
            Ji = J.T @ np.linalg.inv(J @ J.T + 2e-4 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.02 * (rest - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return q

    def ik_error(self, p, R):
        """Best IK solution over several seeds (the wrist limits create local minima)."""
        best = None
        seeds = [self.cmd, np.array(self.r.home_arm, float)] + IK_SEEDS
        for i, s in enumerate(seeds):
            q = self.ik(p, R, np.clip(s, self.lo, self.hi), iters=80)
            pc, Rc = self.fk(q)
            err = np.linalg.norm(pc - p) + 0.1 * np.linalg.norm(rot_log(R @ Rc.T))
            hit = self.self_collides(q)
            cost = err + 0.001 * np.abs(q - self.cmd).max() + (0.3 if hit else 0.0)
            if best is None or cost < best[0]:
                best = (cost, err + (0.05 if hit else 0.0), q)
            if i <= 1 and err < 5e-4 and not hit:
                break
        return best[1], best[2]

    def self_collides(self, q):
        """Would the arm touch the robot's own body (also with the upper arm a bit further in)?"""
        m = self.m
        for pitch, roll in ((0.0, 0.0), (0.0, 0.07), (0.14, 0.0), (-0.14, 0.0)):
            self.d.qpos[self.adr] = q
            self.d.qpos[self.adr[0]] += pitch
            self.d.qpos[self.adr[1]] += roll
            mujoco.mj_kinematics(m, self.d)
            mujoco.mj_comPos(m, self.d)
            mujoco.mj_collision(m, self.d)
            for i in range(self.d.ncon):
                c = self.d.contact[i]
                a, b = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if (a in self.arm_bodies and b in self.body_bodies) or (b in self.arm_bodies and a in self.body_bodies):
                    return True
        return False

    def goto(self, p, R, speed=1.3, closure_fn=None):
        """Move to a pose far away: joint-space interpolation to the best IK solution,
        with a high way-point if that path would sweep low over the table."""
        _, q = self.ik_error(p, R)
        low = min(self.fk(self.cmd + a * (q - self.cmd))[0][2] for a in (0.3, 0.45, 0.6, 0.75, 0.9))
        if low < self.table + 0.115:
            p0, _ = self.fk(self.cmd)
            _, qm = self.ik_error(np.array([0.5 * (p0[0] + p[0]), 0.5 * (p0[1] + p[1]), self.table + 0.19]), R)
            yield from self.move_joints(qm, speed=speed, closure_fn=closure_fn)
        yield from self.move_joints(q, speed=speed, closure_fn=closure_fn)

    def _hand_points(self):
        m = self.m
        out = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if not (name.startswith("right_hand") or name.startswith("right_wrist")):
                continue
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                v = np.array(m.mesh_vert[a:a + n], float)
            else:
                c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
                v = np.array([c + h * np.array([i, j, k]) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
            out.append((g, v))
        return out

    def on_cube(self, q, handq):
        """Is the hand (taking the sensors at face value) resting on top of a cube?"""
        pts = self.world_points(q, handq)
        if pts[:, 2].min() < self.table + 0.022:      # this reading has the hand down at the table
            return False
        for b in self.obs["blocks"].values():
            c = np.array(b["pos"], float)
            near = np.all(np.abs(pts[:, :2] - c[:2]) < 0.03, axis=1)
            if np.any(near) and abs(pts[near, 2].min() - (c[2] + 0.025)) < 0.009:
                return True
        return False

    def lowest(self, q, handq):
        return float(self.world_points(q, handq)[:, 2].min())

    def world_points(self, q, handq):
        self.fk(q, handq)
        mujoco.mj_camlight(self.m, self.d)
        out = []
        for g, v in self.hand_pts:
            b = self.m.geom_bodyid[g]
            Rb = self.d.xmat[b].reshape(3, 3)
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, self.m.geom_quat[g])
            Rw = Rb @ Rg.reshape(3, 3)
            pw = self.d.xpos[b] + Rb @ self.m.geom_pos[g]
            out.append(v @ Rw.T + pw)
        return np.vstack(out)

    # ------------------------------------------------------------------ motion primitives
    def move_joints(self, q1, speed=1.3, closure_fn=None):
        q0 = self.cmd.copy()
        n = max(1, int(np.ceil(np.abs(q1 - q0).max() / (speed * 0.04))))
        for k in range(n):
            a = (k + 1) / n
            self.cmd = q0 + a * (q1 - q0)
            if closure_fn:
                closure_fn()
            yield self._action()

    def move_cart(self, p1, R1, speed=0.25):
        p0, R0 = self.fk(self.cmd)
        w = rot_log(R1 @ R0.T)
        dist = max(np.linalg.norm(p1 - p0) / speed, np.linalg.norm(w) / 2.0)
        n = max(1, int(np.ceil(dist / 0.04)))
        for k in range(n):
            a = (k + 1) / n
            q = self.ik(p0 + a * (p1 - p0), rot_exp(a * w) @ R0, self.cmd, iters=15 if k < n - 1 else 60)
            step = q - self.cmd
            m = max(1, int(np.ceil(np.abs(step).max() / 0.07)))
            base = self.cmd.copy()
            for j in range(m):
                self.cmd = base + step * (j + 1) / m
                yield self._action()

    def settle(self, max_steps=30, tol=0.012):
        ok = 0
        for _ in range(max_steps):
            yield self._action()
            executed = np.array(self.obs["arm_target"], float)
            executed[0] -= self.delta
            if (np.abs(executed - self.cmd).max() < 2e-3 and np.abs(self.true_q() - self.cmd).max() < tol
                    and np.abs(self.obs["qvel"][:7]).max() < 0.08):
                ok += 1
                if ok >= 2:
                    return
            else:
                ok = 0

    def wait(self, n):
        for _ in range(n):
            yield self._action()

    def set_closure(self, c, ramp=8, hold=5):
        c0 = self.closure
        for k in range(ramp):
            self.closure = c0 + (c - c0) * (k + 1) / ramp
            yield self._action()
        for _ in range(40):            # wait until the command has actually been executed
            if abs(self.obs["closure"] - c) < 0.02:
                break
            yield self._action()
        yield from self.wait(hold)

    # ------------------------------------------------------------------ scene helpers
    def block(self, name=None):
        return np.array(self.obs["blocks"][name or self.task["target"]]["pos"], float)

    def in_bin(self, p):
        b = np.array(self.r.bin_xy[self.task["destination"]])
        h = self.r.bin_inner_half_size
        return (np.all(np.abs(p[:2] - b) < h - 0.005) and p[2] < self.table + self.r.bin_wall_height + 0.01
                and p[2] > self.table - 0.02)

    def probe_spot(self, exclude=()):
        """A free patch of table the arm can reach all the way down without touching itself."""
        ranked = self.probe_candidates()
        for _, xy in ranked:
            if any(np.linalg.norm(xy - e) < 0.07 for e in exclude):
                continue
            ok = True
            for z in (0.125, -0.02):
                err, _ = self.ik_error(np.array([xy[0], xy[1], self.table + z]), R_TOP)
                ok = ok and err < 0.004
            if ok:
                return xy
        return ranked[0][1]

    def probe_candidates(self):
        cubes = [np.array(b["pos"][:2], float) for b in self.obs["blocks"].values()]
        target = self.block()[:2]
        bins = [np.array(v) for v in self.r.bin_xy.values()]
        ranked = []
        for x in np.arange(0.25, 0.371, 0.02):
            for y in np.arange(-0.36, 0.041, 0.02):
                clear = 1.0
                for dx in (-0.08, -0.05, -0.02):
                    pt = np.array([x + dx, y])
                    for c in cubes:
                        clear = min(clear, np.linalg.norm(pt - c))
                    for b in bins:
                        clear = min(clear, np.linalg.norm(np.maximum(np.abs(pt - b) - 0.065, 0)) + 0.02)
                score = 3 * min(clear, 0.1) - 0.08 * np.linalg.norm([x - target[0], y - target[1]]) - 0.03 * abs(x - 0.33)
                ranked.append((score, np.array([x, y])))
        ranked.sort(key=lambda s: -s[0])
        return ranked

    # ------------------------------------------------------------------ calibration
    def check_fingers(self, h):
        h = np.array(h)
        self.limp["thumb"] = bool(h[1] > 0.12 and h[2] > -0.08)
        self.limp["index"] = bool(h[3] < 0.5 and h[4] < 0.2)
        self.limp["middle"] = bool(h[5] < 0.5 and h[6] < 0.2)
        self.fingers_checked = True
        self.log("finger check", np.round(h, 2), self.limp)

    def probe(self):
        """Calibrate the shoulder sensor. Implausible readings (the arm hit something) are re-tried."""
        tried, odd = [], []
        for _ in range(3):
            xy = self.probe_spot(tried)
            tried.append(xy)
            est = yield from self.touch(xy)
            if est is None:
                continue
            for good in (0.0, OFFSET_8DEG, -OFFSET_8DEG):
                if abs(est - good) < 0.04:
                    self.set_offset(good)
                    break
            else:
                if odd and abs(odd[-1] - est) < 0.035:
                    self.set_offset(est)
                else:
                    odd.append(est)
                    self.log("probe: implausible offset, probing elsewhere")
                    p, _ = self.fk(self.cmd)
                    yield from self.move_cart(np.array([p[0], p[1], self.table + 0.14]), R_TOP, speed=0.2)
                    continue
            break
        p, _ = self.fk(self.cmd)
        yield from self.move_cart(np.array([p[0], p[1], self.table + 0.13]), R_TOP, speed=0.25)

    def set_offset(self, est):
        # keep the executed (reported) pose and re-express it with the new offset
        rep = np.array(self.obs["arm_target"], float)
        self.delta = est
        self.cmd = rep.copy()
        self.cmd[0] -= self.delta
        self.log(f"shoulder offset set to {np.rad2deg(est):.2f} deg")

    def touch(self, xy):
        """Lower the hand until it meets the table; return the shoulder offset that explains it."""
        start = np.array([xy[0], xy[1], self.table + 0.125])
        cubes0 = {n: np.array(b["pos"], float) for n, b in self.obs["blocks"].items()}
        self.log("probe spot", np.round(xy, 3))
        # finger test on the way: close, read the joints, reopen
        state = {"n": 0, "seen": 0, "done": False}

        def fingers():
            state["n"] += 1
            if not state["done"]:
                self.closure = min(0.75, self.closure + 0.1)
                if self.obs["closure"] > 0.74:
                    state["seen"] += 1
                    if state["seen"] >= 6:
                        self.check_fingers(self.obs["qpos"][7:])
                        state["done"] = True
            else:
                self.closure = max(0.0, self.closure - 0.1)

        state["done"] = self.fingers_checked
        state["n"] = 100 if self.fingers_checked else 0
        yield from self.goto(start, R_TOP, speed=1.2, closure_fn=fingers)
        while not state["done"] and state["n"] < 60:
            fingers()
            yield self._action()
        yield from self.set_closure(0.0, ramp=6, hold=1)
        yield from self.settle()

        # descend until the hand stops following the commands
        z = start[2]
        count = 0
        base = None
        samples = []
        contact = False
        while z > self.table - 0.055:
            z -= 0.0018 if z > self.table + 0.09 else 0.0014
            self.cmd = self.ik(np.array([xy[0], xy[1], z]), R_TOP, self.cmd, iters=20)
            yield self._action()
            executed = np.array(self.obs["arm_target"], float)
            executed[0] -= self.delta
            pa, _ = self.fk(self.true_q())
            pt, _ = self.fk(executed)
            lag = pa[2] - pt[2]
            samples.append(lag)
            if base is None and len(samples) >= 18:
                base = float(np.median(samples[-6:]))
            if base is not None and lag - base > 0.0045:
                count += 1
                if count >= 2:
                    contact = True
                    break
            else:
                count = 0
        if not contact:
            self.log("probe: no contact")
            yield from self.move_cart(start, R_TOP, speed=0.15)
            return None
        self.cmd = self.true_q()       # stop pushing

        qrep = np.array(self.obs["qpos"][:7], float)
        handq = np.array(self.obs["qpos"][7:], float)
        # a reading is worthless if the hand met a cube instead of the table
        if any(np.linalg.norm(np.array(b["pos"]) - cubes0[n]) > 0.005 for n, b in self.obs["blocks"].items()):
            self.log("probe: a cube moved")
            p, _ = self.fk(self.cmd)
            yield from self.move_cart(np.array([p[0], p[1], self.table + 0.14]), R_TOP, speed=0.2)
            return None

        if self.on_cube(qrep, handq):
            self.log("probe: contact may be with a cube")
            p, _ = self.fk(self.cmd)
            yield from self.move_cart(np.array([p[0], p[1], self.table + 0.14]), R_TOP, speed=0.2)
            return None

        def f(dl):
            q = qrep.copy()
            q[0] -= dl
            return self.lowest(q, handq) - self.table

        grid = np.linspace(-0.26, 0.26, 27)
        vals = np.array([f(g) for g in grid])
        cross = [i for i in range(len(grid) - 1) if vals[i] * vals[i + 1] <= 0]
        if cross:
            i = min(cross, key=lambda i: abs(grid[i]))
            a, b = grid[i], grid[i + 1]
            for _ in range(20):
                c = 0.5 * (a + b)
                if f(a) * f(c) <= 0:
                    b = c
                else:
                    a = c
            est = 0.5 * (a + b)
        else:
            est = float(grid[np.argmin(np.abs(vals))])
        self.log(f"probe contact at cmd z={z - self.table:.3f}, raw offset {np.rad2deg(est):.2f} deg")
        if abs(est) > 0.22:        # far beyond any sensor error: the arm hit something else
            p, _ = self.fk(self.cmd)
            yield from self.move_cart(np.array([p[0], p[1], self.table + 0.14]), R_TOP, speed=0.2)
            return None
        return est

    # ------------------------------------------------------------------ grasp and place
    def grasp_offset(self):
        off = np.zeros(3)
        if self.limp["index"] and not self.limp["middle"]:
            off[2] = -0.019
        elif self.limp["middle"] and not self.limp["index"]:
            off[2] = 0.019
        return off

    def choose_grasp(self, attempt):
        p = self.block()
        yaw0 = (self.obs["blocks"][self.task["target"]]["yaw"] + np.pi / 4) % (np.pi / 2) - np.pi / 4
        others = [np.array(b["pos"], float) for n, b in self.obs["blocks"].items() if n != self.task["target"]]
        off = self.grasp_offset()
        cands = []
        for k in (0, -1, 1):
            yaw = yaw0 + k * np.pi / 2
            if abs(yaw) > 1.9:
                continue
            R = rz(yaw) @ R_TOP
            site = p - R @ off
            err, _ = self.ik_error(site, R)
            err2, _ = self.ik_error(site + [0, 0, 0.1], R)
            cost = 20 * (err + err2) + 0.25 * abs(yaw)
            # the closing fingers and the thumb must not land on a bin wall
            for lx, lz in ((0.06, 0.03), (0.06, -0.03), (0.085, 0.03), (0.085, -0.03), (-0.06, 0.0)):
                pt = (site + R @ np.array([lx, 0, lz]))[:2]
                for bxy in self.r.bin_xy.values():
                    d = np.linalg.norm(np.maximum(np.abs(pt - np.array(bxy)) - 0.061, 0))
                    if d < 0.018:
                        cost += 3 * (0.4 + 30 * (0.018 - d))
            for o in others:
                if abs(o[2] - p[2]) > 0.08:
                    continue
                for lx, ly, rad in ((-0.055, 0.0, 0.055), (0.05, 0.0, 0.06), (-0.075, -0.05, 0.05)):
                    pt = site + R @ np.array([lx, ly, 0])
                    d = np.linalg.norm(pt[:2] - o[:2])
                    cost += 25 * max(0.0, rad - d)
            cands.append((cost, k, yaw))
        cands.sort()
        cost, k, yaw = cands[(attempt // 2) % len(cands)]
        # (offset in the hand frame, extra height, finger pitch) for successive attempts
        tweaks = [((0, 0, 0), 0, 0), ((-0.01, 0, 0), 0, -0.15), ((0, 0, 0), 0.01, 0), ((0.01, 0, 0), 0, 0.2),
                  ((0, 0, 0.012), 0, 0), ((0, 0, -0.012), 0, 0), ((0.012, -0.012, 0), 0, 0), ((0, 0.012, 0), 0, 0)]
        extra, dz, pitch = tweaks[attempt % len(tweaks)]
        tilt = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
        R = rz(yaw) @ tilt @ R_TOP
        off = off + np.array(extra, float)
        return R, p - R @ off + np.array([0, 0, dz]), yaw

    def pick(self, attempt):
        R, site, yaw = self.choose_grasp(attempt)
        self.log(f"grasp attempt {attempt}: yaw {yaw:.2f}, cube {np.round(self.block(), 3)}")
        yield from self.set_closure(0.0, ramp=4, hold=0)
        pcur, _ = self.fk(self.cmd)
        zt = self.table + 0.14
        if pcur[2] < zt - 0.03:
            yield from self.move_cart(np.array([pcur[0], pcur[1], zt]), R_TOP, speed=0.25)
        above = np.array([site[0], site[1], self.table + 0.13])
        yield from self.goto(above, R)
        yield from self.settle()
        # descend (cube pose re-read in case it moved)
        R, site, _ = self.choose_grasp(attempt)
        yield from self.move_cart(np.array([site[0], site[1], self.table + 0.13]), R, speed=0.15)
        # pre-shape: half-curled fingers reach less far forward (clear of bin walls and cube top)
        yield from self.set_closure(0.35, ramp=4, hold=1)
        site[2] = max(site[2], self.table + 0.022)
        yield from self.move_cart(site, R, speed=0.17)
        yield from self.settle(tol=0.008)
        yield from self.set_closure(1.0, ramp=12, hold=7)
        self.grasp_R = R
        yield from self.move_cart(np.array([site[0], site[1], self.table + 0.15]), R, speed=0.2)
        yield from self.settle()
        pa, _ = self.fk(self.true_q())
        lifted = self.block()[2] > self.table + 0.07
        ok = lifted and np.linalg.norm(self.block() - pa) < 0.04
        self.log("lifted" if ok else "grasp failed", np.round(self.block(), 3), "site", np.round(pa, 3))
        if lifted and not ok:          # caught by an edge: put it back down before letting go
            p = self.fk(self.cmd)[0]
            yield from self.move_cart(p + [0, 0, self.table + 0.03 - self.block()[2]], R, speed=0.15)
            yield from self.settle()
            yield from self.set_closure(0.0, ramp=12, hold=3)
            yield from self.move_cart(self.fk(self.cmd)[0] + [0, 0, 0.12], R, speed=0.15)
        return ok

    def held(self, rel):
        pa, Ra = self.fk(self.true_q())
        return np.linalg.norm(self.block() - (pa + Ra @ rel)) < 0.05 and self.block()[2] > self.table + 0.02

    def place(self):
        b = np.array(self.r.bin_xy[self.task["destination"]], float)
        pa, Ra = self.fk(self.true_q())
        rel = Ra.T @ (self.block() - pa)       # cube in the hand frame
        high = np.array([b[0], b[1], self.table + 0.14])
        # pick a reachable hand orientation over the bin, preferring the current one
        low = np.array([b[0], b[1], self.table + 0.05])
        opts = []
        yaws = (0.6, 0.3, 0.0, 0.9) if b[1] > -0.18 else (-0.2, 0.0, -0.45, 0.2)
        for R in [self.grasp_R] + [rz(y) @ R_TOP for y in yaws]:
            e1, _ = self.ik_error(high - R @ rel, R)
            e2, _ = self.ik_error(low - R @ rel, R)
            opts.append((e1 + e2, len(opts), R))
            if max(e1, e2) < 0.004:
                break
        R = min(opts, key=lambda o: o[:2])[2]
        goal = high - R @ rel
        yield from self.goto(goal, R)
        yield from self.settle()
        for _ in range(2):
            if not self.held(rel):
                return False
            e = high - self.block()
            if np.linalg.norm(e[:2]) < 0.01:
                break
            goal = goal + np.clip(e, -0.08, 0.08)
            yield from self.move_cart(goal, R, speed=0.15)
            yield from self.settle()
        if not self.held(rel):
            return False
        # lower into the bin
        zc = self.table + 0.048
        e = np.array([b[0], b[1], zc]) - self.block()
        e[:2] = np.clip(e[:2], -0.04, 0.04)
        goal = self.fk(self.cmd)[0] + e
        yield from self.move_cart(goal, R, speed=0.18)
        yield from self.settle(tol=0.01)
        e = np.array([b[0], b[1], zc]) - self.block()
        if np.linalg.norm(e[:2]) > 0.015 or abs(e[2]) > 0.012:
            goal = self.fk(self.cmd)[0] + np.clip(e, -0.04, 0.04)
            yield from self.move_cart(goal, R, speed=0.1)
            yield from self.settle(tol=0.01)
        self.log("release at cube", np.round(self.block(), 3), "bin", b)
        yield from self.set_closure(0.0, ramp=12, hold=3)
        p = self.fk(self.cmd)[0]
        yield from self.move_cart(p + [0, 0, 0.11], R, speed=0.15)
        yield from self.wait(12)
        return True

    def _policy(self, calibrate=True):
        if calibrate:
            yield from self.probe()
        attempt = 0
        while True:
            p = self.block()
            if self.in_bin(p):
                pa, _ = self.fk(self.true_q())
                if np.linalg.norm(p - pa) > 0.09 and self.closure < 0.05:
                    yield from self.wait(5)
                    continue
                # still close to the hand: let go and lift away
                yield from self.set_closure(0.0)
                yield from self.move_cart(self.fk(self.cmd)[0] + [0, 0, 0.1], self.fk(self.cmd)[1], speed=0.15)
                yield from self.wait(15)
                continue
            if attempt == 4:
                self.log("repeated failures: recalibrating")
                yield from self.set_closure(0.0)
                self.delta_prev = self.delta
                yield from self.move_cart(self.fk(self.cmd)[0] + [0, 0, 0.08], R_TOP, speed=0.25)
                yield from self.probe()
            ok = yield from self.pick(attempt)
            attempt += 1
            if ok:
                yield from self.place()
