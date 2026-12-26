import numpy as np
import mujoco

FINGER_JOINTS = {"thumb": [0, 1, 2], "index": [3, 4], "middle": [5, 6]}
OFF8 = np.deg2rad(8.0)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def site_rot(psi):
    """Top-down grasp: site x horizontal at yaw psi, site y (palm) pointing down."""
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
        self.adr = np.asarray(robot.arm_qpos_adr)
        self.dof = np.asarray(robot.arm_dof_adr)
        self.hadr = np.asarray(robot.hand_qpos_adr)
        self.lo = np.asarray(robot.arm_lower)
        self.hi = np.asarray(robot.arm_upper)
        # preferred arm posture: elbow out, away from the torso
        self.post = np.array([0.2, -1.3, -0.3, 0.0, -1.2, -0.4, -0.2])
        self.table = robot.table_height
        self.half = robot.block_half_size
        self.off = 0.0            # estimated shoulder pitch sensor error (rad)
        self.cmd = None           # last command (sensor frame)
        self.closure = 0.0
        self.gen = None
        self.obs = None
        self.limp = set()
        self.hq0 = None
        self.hmove = np.zeros(7)
        self.hist = []
        self.delay = 0
        self._hand_geoms()

    # ------------------------------------------------------------------ kinematics
    def _hand_geoms(self):
        m = self.m
        self.geoms = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if not (name.startswith("right_hand") or name == "right_wrist_yaw_link"):
                continue
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                V = np.array(m.mesh_vert[a:a + n], float)
            else:
                s = m.geom_size[g]
                V = np.array([[i * s[0], j * s[1], k * s[2]]
                              for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
            self.geoms.append((g, V))

    def _set(self, q_true, hand=None):
        self.d.qpos[self.adr] = q_true
        if hand is not None:
            self.d.qpos[self.hadr] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q_true):
        self._set(q_true)
        return (self.d.site_xpos[self.sid].copy(),
                self.d.site_xmat[self.sid].reshape(3, 3).copy())

    def lowest(self, q_true, hand):
        self._set(q_true, hand)
        z = 10.0
        for g, V in self.geoms:
            R = self.d.geom_xmat[g].reshape(3, 3)
            z = min(z, self.d.geom_xpos[g][2] + (V @ R[2]).min())
        return z

    def evec(self):
        e = np.zeros(7)
        e[0] = self.off
        return e

    def ik(self, p, R, q0, iters=25):
        q = q0.copy()
        m, d = self.m, self.d
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        for _ in range(iters):
            self._set(q)
            Rc = d.site_xmat[self.sid].reshape(3, 3)
            ep = p - d.site_xpos[self.sid]
            eo = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1])
                        + np.cross(Rc[:, 2], R[:, 2]))
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(eo) < 2e-3:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dof], 0.3 * jr[:, self.dof]])
            e = np.r_[ep, 0.3 * eo]
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.05 * (self.post - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return q

    def ik_err(self, p, R, q):
        pc, Rc = self.fk(q)
        err = np.linalg.norm(p - pc) + 0.1 * np.linalg.norm(R - Rc)
        return err + (0.03 if self.self_collides(q) else 0.0)

    def self_collides(self, q):
        m, d = self.m, self.d
        self._set(q)
        mujoco.mj_collision(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > -0.002:
                continue
            names = m.body(m.geom_bodyid[c.geom1]).name + " " + m.body(m.geom_bodyid[c.geom2]).name
            if "right_" in names and "block" not in names and "table" not in names:
                return True
        return False

    # ------------------------------------------------------------------ main loop
    def act(self, obs):
        self.obs = obs
        hq = np.array(obs["qpos"][7:14], float)
        if self.hq0 is None:
            self.hq0 = hq.copy()
        self.hmove = np.maximum(self.hmove, np.abs(hq - self.hq0))
        if self.gen is None:
            self.cmd = np.array(obs["arm_target"], float)
            self.gen = self.script()
            a = next(self.gen)
        else:
            a = self.gen.send(obs)
        return a

    def out(self):
        return np.r_[np.clip(self.cmd, self.lo, self.hi), self.closure]

    def step_to(self, q):
        self.cmd = self.cmd + np.clip(q - self.cmd, -0.075, 0.075)

    # ------------------------------------------------------------------ primitives
    def move_joint(self, q_goal, speed=1.6, closure_fn=None):
        """q_goal in the true frame."""
        start = self.cmd.copy()
        goal = q_goal + self.evec()
        n = max(1, int(np.ceil(np.abs(goal - start).max() / (speed * 0.04))))
        for i in range(1, n + 1):
            s = i / n
            self.step_to(start + (goal - start) * s)
            if closure_fn:
                self.closure = closure_fn()
            yield self.out()

    def move_cart(self, p, R, speed=0.15, closure_fn=None):
        p0, R0 = self.fk(self.cmd - self.evec())
        ang = np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1))
        n = max(1, int(np.ceil(max(np.linalg.norm(p - p0) / (speed * 0.04), ang / 0.06))))
        q = self.cmd - self.evec()
        for i in range(1, n + 1):
            s = i / n
            U, _, Vt = np.linalg.svd((1 - s) * R0 + s * R)
            q = self.ik(p0 + (p - p0) * s, U @ Vt, q, 8 if i < n else 40)
            self.step_to(q + self.evec())
            if closure_fn:
                self.closure = closure_fn()
            yield self.out()
        for _ in range(20):
            if np.abs(q + self.evec() - self.cmd).max() < 1e-4:
                break
            self.step_to(q + self.evec())
            yield self.out()

    def wait(self, tmin=0.08, tmax=1.6):
        """Hold until the command has been executed and the arm and hand are still."""
        t0 = self.obs["t"]
        prev = None
        still = 0
        while True:
            yield self.out()
            o = self.obs
            q = np.array(o["qpos"], float)
            el = o["t"] - t0
            executed = (np.abs(np.array(o["arm_target"]) - np.clip(self.cmd, self.lo, self.hi)).max() < 2e-3
                        and abs(o["closure"] - self.closure) < 0.01)
            if prev is not None and executed:
                if (np.abs(q[:7] - prev[:7]).max() < 0.004 and np.abs(q[7:] - prev[7:]).max() < 0.03
                        and np.abs(q[:7] - o["arm_target"]).max() < 0.012):
                    still += 1
                else:
                    still = 0
            prev = q
            if el >= tmin and still >= 2:
                return
            if el >= tmax:
                return

    def set_closure(self, c, dur=0.5):
        c0 = self.closure
        n = max(1, int(dur / 0.04))
        for i in range(1, n + 1):
            self.closure = c0 + (c - c0) * i / n
            yield self.out()

    # ------------------------------------------------------------------ planning
    def bpos(self, c):
        return np.array(self.obs["blocks"][c]["pos"], float)

    def yaw_of(self, c):
        return float(self.obs["blocks"][c]["yaw"])

    def choose_psi(self, c, penalize=True):
        """Pick which pair of cube faces to pinch."""
        pos = self.bpos(c)
        yaw = self.yaw_of(c)
        best = None
        others = [self.bpos(o)[:2] for o in self.obs["blocks"] if o != c]
        for k in range(-3, 4):
            psi = wrap(yaw + k * np.pi / 2)
            if psi < -0.62 or psi > 1.35:
                continue
            R = site_rot(psi)
            cost = 0.25 * abs(psi - 0.3)
            if penalize:
                for off_x, w in ((-0.06, 1.0), (-0.09, 0.5), (0.07, 0.7)):
                    pt = pos[:2] + R[:2, 0] * off_x
                    for o in others:
                        cost += w * max(0.0, 0.065 - np.linalg.norm(pt - o)) * 30
            for h in (0.0, 0.09):
                p = pos + [0, 0, h]
                q = self.ik(p, R, self.post, 60)
                cost += 20 * self.ik_err(p, R, q)
            if best is None or cost < best[0]:
                best = (cost, psi)
        if best is None:
            return 0.3
        return best[1]

    def choose_probe(self, psi):
        """Grasp-site xy for the table touch test (the thumb is ~5 cm behind it)."""
        R = site_rot(psi)
        cubes = [self.bpos(o)[:2] for o in self.obs["blocks"]]
        tgt = self.bpos(self.task["target"])[:2]
        cand = []
        for tx in np.arange(0.19, 0.32, 0.02):
            for ty in np.arange(-0.34, 0.03, 0.02):
                thumb = np.array([tx, ty])
                clear = 1.0
                for dx in (-0.045, 0.0, 0.045):
                    pt = thumb + [dx, 0]
                    for o in cubes:
                        clear = min(clear, np.linalg.norm(pt - o))
                site = thumb + R[:2, 0] * 0.047
                if site[0] > 0.34:
                    continue
                score = min(clear, 0.085) * 10 - np.linalg.norm(site - tgt) * 1.0
                cand.append((score, site[0], site[1]))
        cand.sort(reverse=True)
        best = None
        for score, x, y in cand[:40:2]:
            err = 0.0
            for z, dz_x in ((0.885, 0.0), (0.76, 0.0), (0.80, 0.035)):
                p = np.array([x + dz_x, y, z])
                err = max(err, self.ik_err(p, R, self.ik(p, R, self.post, 60)))
            total = score - 30 * max(0.0, err - 0.004)
            if best is None or total > best[0]:
                best = (total, np.array([x, y]))
            if err < 0.004:
                break
        return best[1]

    # ------------------------------------------------------------------ probe
    def probe(self, psi):
        """Lower the open hand until the thumb touches the table; this measures the
        true hand height and so the shoulder-pitch sensor error."""
        R = site_rot(psi)
        xy = self.choose_probe(psi)
        z_top, z_bot = 0.885, 0.752
        p_top = np.array([xy[0], xy[1], z_top])
        t0 = self.obs["t"]

        def pulse():
            return 0.75 if self.obs["t"] - t0 < 0.4 else 0.0

        start, _ = self.fk(self.cmd - self.evec())
        high = np.array([xy[0] - 0.04, 0.5 * (xy[1] + start[1]), 0.97])
        yield from self.move_cart(high, R, 0.45, pulse)
        yield from self.move_cart(p_top, R, 0.4, pulse)
        while self.obs["t"] - t0 < 0.45:
            self.closure = pulse()
            yield self.out()
        self.closure = 0.0
        yield from self.wait(0.2, 1.8)
        for name, js in FINGER_JOINTS.items():
            if self.hmove[js].max() < 0.1:
                self.limp.add(name)
        ref = np.array(self.obs["qpos"][7:14], float)
        cubes0 = {c: self.bpos(c) for c in self.obs["blocks"]}
        q = self.cmd - self.evec()
        z = z_top
        base_err = []
        contact = None
        noise = 0.0
        k = 0
        extra = 0
        prevh = ref
        while True:
            if z > z_bot:
                z -= 0.0022
                q = self.ik(np.array([xy[0], xy[1], z]), R, q, 6)
                self.step_to(q + self.evec())
            else:
                extra += 1
                if extra > self.delay + 8:
                    break
            yield self.out()
            k += 1
            o = self.obs
            h = np.array(o["qpos"][7:14], float)
            err = np.abs(np.array(o["arm_target"]) - np.array(o["qpos"][:7])).max()
            moving = np.abs(np.array(o["arm_target"]) - self.cmd).max() > 1e-4
            dev = np.abs(h - ref).max()
            if k <= self.delay + 6:
                base_err.append(err)
                noise = max(noise, np.abs(h - prevh).max())
                prevh = h
                continue
            thr_h = max(0.006, 3.0 * noise)
            thr_e = max(0.011, 2.5 * np.percentile(base_err, 90))
            cube_hit = any(np.linalg.norm(self.bpos(c) - cubes0[c]) > 0.004 for c in cubes0)
            if dev > thr_h or (err > thr_e and moving) or cube_hit:
                contact = (np.array(o["qpos"][:7], float), h, ref, cube_hit)
                break

        if contact is None:
            est = -OFF8  # hand never reached the table: it is higher than it reads
        else:
            qs, h, href, cube_hit = contact
            hh = href
            # true height at contact is the table; solve for the pitch error
            grid = np.linspace(-0.22, 0.22, 221)
            zs = np.array([self.lowest(qs - np.r_[g, np.zeros(6)], hh) for g in grid])
            est = float(grid[np.argmin(np.abs(zs - (self.table - 0.001)))])
            if cube_hit:
                est = 0.0
        print(f"probe: contact={contact is not None} est_deg={np.rad2deg(est):.2f} limp={sorted(self.limp)} delay={self.delay}")
        if abs(est) < np.deg2rad(3.8):
            new = 0.0
        elif abs(abs(est) - OFF8) < np.deg2rad(3.0):
            new = float(np.sign(est) * OFF8)
        else:
            new = float(np.clip(est, -0.2, 0.2))
        # leave the table straight up (in the sensor frame we were working in)
        pc, _ = self.fk((contact[0] if contact else self.cmd) - self.evec())
        self.off = new
        pc_true, _ = self.fk((contact[0] if contact else self.cmd) - self.evec())
        up = np.array([pc_true[0], pc_true[1], 0.89])
        yield from self.move_cart(up, R, 0.25)

    def measure_delay(self):
        """Run the first few steps: nudge the wrist and time the response."""
        start = self.cmd.copy()
        nudge = start.copy()
        nudge[6] += 0.05
        self.cmd = nudge
        for i in range(1, 16):
            yield self.out()
            if abs(self.obs["arm_target"][6] - nudge[6]) < 2e-3:
                self.delay = i - 1
                return
            if i >= 2:
                pass
        self.delay = 14

    # ------------------------------------------------------------------ pick & place
    def grasp_offsets(self):
        """(cube position in the site frame x, z; site height above cube centre)."""
        if "thumb" in self.limp:
            return 0.008, 0.014, 0.000
        if "index" in self.limp:
            return -0.004, -0.012, 0.020
        if "middle" in self.limp:
            return 0.006, 0.018, 0.018
        return -0.004, 0.0, 0.001

    def pick(self):
        tgt = self.task["target"]
        psi = self.choose_psi(tgt)
        R = site_rot(psi)
        c = self.bpos(tgt)
        dx, dz, hgt = self.grasp_offsets()
        g = c - R[:, 0] * dx - R[:, 2] * dz
        g[2] = c[2] + hgt
        pre = g - R[:, 0] * 0.028
        above = pre.copy()
        above[2] = max(0.89, c[2] + 0.085)
        # would the closing fingers sweep into a bin wall? then curl them part way
        # first and come straight down
        tight = False
        for fwd in (0.075, 0.095):
            front = g[:2] + R[:2, 0] * fwd
            for b in self.robot.bin_xy.values():
                if np.abs(front - np.array(b)).max() < self.robot.bin_inner_half_size + 0.015:
                    tight = True
        if tight:
            pre = g.copy()
            above[:2] = g[:2]
        yield from self.set_closure(0.33 if tight else 0.0, 0.04)
        q_above = self.ik(above, R, self.cmd - self.evec(), 120)
        if self.ik_err(above, R, q_above) > 0.01:
            q_above = self.ik(above, R, self.post, 150)
        yield from self.move_joint(q_above, 1.6)
        yield from self.wait(0.04, 1.2)
        yield from self.move_cart(pre, R, 0.2)
        # recompute in case the cube was disturbed
        c2 = self.bpos(tgt)
        if np.linalg.norm(c2 - c) > 0.008:
            return False
        yield from self.move_cart(g, R, 0.1)
        yield from self.wait(0.04, 1.2)
        # fingers first (slowly, so they arrive in front of the cube), then the thumb
        yield from self.set_closure(0.5, 0.6)
        yield from self.wait(0.12, 0.9)
        yield from self.set_closure(1.0, 0.6 if "thumb" not in self.limp else 1.0)
        yield from self.wait(0.16, 1.2)
        up = g.copy()
        up[2] = 0.915
        z0 = self.bpos(tgt)[2]
        yield from self.move_cart(up, R, 0.2)
        yield from self.wait(0.08, 1.0)
        ps, _ = self.fk(np.array(self.obs["qpos"][:7]) - self.evec())
        c3 = self.bpos(tgt)
        held = c3[2] - z0 > 0.04 and np.linalg.norm(c3 - ps) < 0.075
        print(f"pick: held={held} cube={np.round(c3, 3)} site={np.round(ps, 3)} psi={psi:.2f} t={self.obs['t']:.2f}")
        return held

    def hand_pose(self):
        return self.fk(np.array(self.obs["qpos"][:7]) - self.evec())

    def held(self):
        ps, _ = self.hand_pose()
        c = self.bpos(self.task["target"])
        return np.linalg.norm(c - ps) < 0.085 and c[2] > self.table + 0.045

    def place(self):
        tgt, dst = self.task["target"], self.task["destination"]
        _, R = self.fk(self.cmd - self.evec())
        psi = float(np.arctan2(R[1, 0], R[0, 0]))
        d = self.bpos(dst)
        # keep the orientation if the arm can reach with it, otherwise pick another
        def err_at(a):
            p = d + [0, 0, 0.06]
            return self.ik_err(p, site_rot(a), self.ik(p, site_rot(a), self.cmd - self.evec(), 100))
        if err_at(psi) > 0.008:
            for a in (0.3, 0.0, 0.6, -0.3, 0.9):
                if err_at(a) < 0.008:
                    psi = a
                    break
        R = site_rot(psi)
        corr = np.zeros(3)

        def target_site(h):
            ps, Rs = self.hand_pose()
            rel = Rs.T @ (self.bpos(tgt) - ps)
            des = self.bpos(dst) + [0, 0, 2 * self.half + h]
            return des - R @ rel, des

        for h, speed, ncorr in ((0.045, 0.3, 1), (0.014, 0.12, 2), (0.001, 0.05, 1)):
            p, des = target_site(h)
            yield from self.move_cart(p + corr, R, speed)
            yield from self.wait(0.04, 1.2)
            for _ in range(ncorr):
                if not self.held() and h > 0.0:
                    return False
                des = self.bpos(dst) + [0, 0, 2 * self.half + h]
                e = des - self.bpos(tgt)
                low = h < 0.005
                if low:
                    e[2] = min(e[2], 0.0)
                if np.linalg.norm(e[:2]) < 0.004 and abs(e[2]) < 0.003:
                    break
                p_now, _ = self.fk(self.cmd - self.evec())
                if low and np.linalg.norm(e[:2]) < 0.009:
                    yield from self.move_cart(p_now + [0, 0, e[2]], R, 0.05)
                    yield from self.wait(0.04, 0.8)
                    break
                if low:
                    # lift slightly before shifting sideways
                    yield from self.move_cart(p_now + [0, 0, 0.008], R, 0.08)
                    p_now, _ = self.fk(self.cmd - self.evec())
                    yield from self.move_cart(p_now + [e[0], e[1], 0], R, 0.05)
                    yield from self.wait(0.04, 1.0)
                    p_now, _ = self.fk(self.cmd - self.evec())
                    e2 = self.bpos(dst)[2] + 2 * self.half + 0.001 - self.bpos(tgt)[2]
                    yield from self.move_cart(p_now + [0, 0, min(e2, 0)], R, 0.05)
                else:
                    yield from self.move_cart(p_now + e, R, 0.08)
                yield from self.wait(0.04, 1.0)
        e = self.bpos(dst) + [0, 0, 2 * self.half] - self.bpos(tgt)
        print(f"place: err={np.round(e, 4)} t={self.obs['t']:.2f}")
        # Drop the finger targets to where the fingers already are (the thumb opens
        # at once); otherwise still-squeezing fingers drag the cube off the stack.
        h = np.array(self.obs["qpos"][7:14], float)
        live = [h[j] for name, j in (("index", 3), ("middle", 5)) if name not in self.limp]
        if live:
            self.closure = float(np.clip(min(live) / 3.0 - 0.01, 0.0, 0.5))
        yield from self.wait(0.12, 1.0)
        yield from self.set_closure(0.0, 0.6)
        yield from self.wait(0.12, 1.2)
        p_now, _ = self.fk(self.cmd - self.evec())
        back = p_now - R[:, 0] * 0.022 + [0, 0, 0.004]
        yield from self.move_cart(back, R, 0.08)
        yield from self.wait(0.04, 0.8)
        yield from self.move_cart(back + [0, 0, 0.075], R, 0.15)
        yield from self.wait(0.6, 1.4)
        return True

    def done(self):
        t, d = self.bpos(self.task["target"]), self.bpos(self.task["destination"])
        return np.linalg.norm(t[:2] - d[:2]) < 0.019 and abs(t[2] - d[2] - 2 * self.half) < 0.009

    def script(self):
        yield from self.measure_delay()
        psi = self.choose_psi(self.task["target"])
        yield from self.probe(psi)
        fails = 0
        while True:
            ok = yield from self.pick()
            if ok:
                yield from self.place()
                if self.done():
                    print(f"done t={self.obs['t']:.2f}")
                    while self.done():
                        yield self.out()
            else:
                fails += 1
                yield from self.set_closure(0.0, 0.3)
                p, R = self.fk(self.cmd - self.evec())
                yield from self.move_cart(np.array([p[0], p[1], max(p[2], 0.91)]), R, 0.2)
                # try other shoulder calibrations
                # two misses in a row: doubt the shoulder calibration and try others
                if fails % 2 == 0:
                    if fails == 2:
                        first = self.off
                        self.alts = [b for b in (0.0, OFF8, -OFF8) if abs(b - first) > 0.05] + [first]
                    self.off = self.alts[(fails // 2 - 1) % len(self.alts)]
                print(f"retry {fails}: off={np.rad2deg(self.off):.1f}")
            yield self.out()
