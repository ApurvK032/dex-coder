import numpy as np
import mujoco

DEG = np.pi / 180.0
# cube centre sits this far behind the grasp site (towards the thumb), so that the
# curling finger tips come down beside the cube instead of pressing on its top
GRASP_X = 0.007
# grasp-site height above the table where the calibration touch starts
TOUCH_START = 0.125


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rdes(psi):
    """Top-down hand orientation: fingers along heading psi, palm facing down."""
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
        self.arm = np.array(robot.arm_qpos_adr)
        self.dof = np.array(robot.arm_dof_adr)
        self.hand = np.array(robot.hand_qpos_adr)
        self.target = task["target"]
        self.bin = np.array(robot.bin_xy[task["destination"]], float)
        self.table = robot.table_height
        self.half = robot.block_half_size
        self.bias = np.zeros(7)          # sensor reading minus true angle
        self.stuck = {}                  # joint index -> measured (true) angle
        self.latency = 0
        self.step = 0
        self.index_limp = False
        self.middle_limp = False
        self.closure = 0.0
        self.cmd = np.array(robot.home_arm, float)
        self.first_cmd_step = None
        self.latency_known = False
        self.pos = None
        self.psi = 0.0
        self.obs = None
        self.gen = None
        self._collect_hand_points()
        self.rest = np.array([0.0, -0.5, 0.0, 0.5, 0.0, 0.0, 0.0])
        self.body_names = [self.m.body(i).name for i in range(self.m.nbody)]
        self.max_step = 0.079
        self.sent = []
        self.prev_target = None
        self.q_start = None

    # ------------------------------------------------------------ kinematics
    def _collect_hand_points(self):
        m = self.m
        self.hand_pts = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if not (name.startswith("right_hand") or name == "right_wrist_yaw_link"):
                continue
            if not m.geom_contype[g] and not m.geom_conaffinity[g]:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                pts = np.array(m.mesh_vert[a:a + n], float)
            else:
                s = m.geom_size[g]
                pts = np.array([[i * s[0], j * s[1], k * s[2]] for i in (-1, 1)
                                for j in (-1, 1) for k in (-1, 1)], float)
            self.hand_pts.append((g, pts))

    def _set(self, q, hand=None):
        self.d.qpos[self.arm] = q
        if hand is not None:
            self.d.qpos[self.hand] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q):
        self._set(q)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def lowest(self, q, hand):
        self._set(q, hand)
        z = 10.0
        for g, pts in self.hand_pts:
            R = self.d.geom_xmat[g].reshape(3, 3)
            z = min(z, float((pts @ R[2]).min() + self.d.geom_xpos[g][2]))
        return z

    def ik(self, p, R, q0, iters=60):
        m, d = self.m, self.d
        q = q0.copy()
        for j, v in self.stuck.items():
            q[j] = v - self.bias[j]
        lo, hi = self.r.arm_lower + 0.01, self.r.arm_upper - 0.01
        free = np.ones(7)
        for j in self.stuck:
            free[j] = 0.0
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        # with a jammed joint, favour position over exact orientation
        wo = 0.1 if self.stuck else 0.3
        if self.stuck:
            iters *= 3
        for _ in range(iters):
            self._set(q)
            cp = d.site_xpos[self.sid]
            cR = d.site_xmat[self.sid].reshape(3, 3)
            ep = p - cp
            eo = 0.5 * (np.cross(cR[:, 0], R[:, 0]) + np.cross(cR[:, 1], R[:, 1]) + np.cross(cR[:, 2], R[:, 2]))
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(eo) < 5e-3:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dof], wo * jr[:, self.dof]]) * free
            err = np.r_[ep, wo * eo]
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Ji @ err + (np.eye(7) - Ji @ J) @ (0.03 * (self.rest - q) * free)
            q = np.clip(q + np.clip(dq * free, -0.2, 0.2), lo, hi)
        self._set(q)
        e = np.linalg.norm(p - d.site_xpos[self.sid])
        cR = d.site_xmat[self.sid].reshape(3, 3)
        e += 0.05 * np.linalg.norm(cR - R)
        return q, e

    def self_collision(self, q):
        m, d = self.m, self.d
        d.qpos[:] = m.qpos0
        self._set(q)
        mujoco.mj_collision(m, d)
        for k in range(d.ncon):
            c = d.contact[k]
            a = self.body_names[m.geom_bodyid[c.geom1]]
            b = self.body_names[m.geom_bodyid[c.geom2]]
            for u, v in ((a, b), (b, a)):
                if u.startswith("right_") and (v.startswith("torso") or v.startswith("pelvis")
                                               or v.startswith("waist") or "hip" in v):
                    return True
        return False

    def solve(self, p, psi, seed):
        """IK with restarts; the returned error penalises self-collision."""
        R = rdes(psi)
        q, e = self.ik(p, R, seed, 80)
        e += 0.03 * self.self_collision(q)
        if e > 0.008:
            for s in (self.rest, np.array([0.2, -0.3, -0.3, 0.6, 0, 0, 0.0]),
                      np.array([-0.3, -0.8, 0.3, 0.3, 0, 0, 0.0])):
                q2, e2 = self.ik(p, R, np.array(s, float), 100)
                e2 += 0.03 * self.self_collision(q2)
                if e2 < e - 0.003:
                    q, e = q2, e2
        return q, e

    # ------------------------------------------------------------ observation
    def q_true(self):
        return self.obs["qpos"][:7] - self.bias

    def cube(self, name=None):
        return np.array(self.obs["blocks"][name or self.target]["pos"], float)

    def cube_axis_yaw(self):
        w, x, y, z = self.obs["blocks"][self.target]["quat"]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        k = int(np.argmin(np.abs(R[2])))
        yaw = np.arctan2(R[1, k], R[0, k])
        return (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4

    def in_bin(self):
        p = self.cube()
        h = self.r.bin_inner_half_size
        return (abs(p[0] - self.bin[0]) < h and abs(p[1] - self.bin[1]) < h
                and p[2] < self.table + self.r.bin_wall_height + 0.01)

    # ------------------------------------------------------------ primitives
    def act(self, obs):
        self.obs = obs
        if self.step == 0:
            self.target0 = np.array(obs["arm_target"], float)
        if self.gen is None:
            self.gen = self.script()
        if (not self.latency_known and self.first_cmd_step is not None
                and np.max(np.abs(obs["arm_target"] - self.target0)) > 1e-4):
            self.latency = max(0, self.step - self.first_cmd_step - 1)
            self.latency_known = True
            if self.latency:
                print("latency steps", self.latency)
        try:
            next(self.gen)
        except StopIteration:
            self.gen = self.idle()
            next(self.gen)
        if self.first_cmd_step is None and np.max(np.abs(self.cmd - self.r.home_arm)) > 1e-4:
            self.first_cmd_step = self.step
        self.step += 1
        # a speed-limited arm executes less than asked: slow down so the path stays straight
        # adaptive-speed and jammed-joint detection (below) are disabled: they broke
        # operation with late commands
        return np.r_[self.cmd, self.closure]
        target = np.array(obs["arm_target"], float)
        if self.latency_known and len(self.sent) > self.latency + 2 and self.prev_target is not None:
            if np.abs(target - self.sent[-2 - self.latency]).max() > 0.012:
                moved = np.abs(target - self.prev_target).max()
                if 0.01 < moved < self.max_step - 0.003:
                    self.max_step = max(0.015, moved)
        self.prev_target = target
        # a jammed joint never leaves its start angle: plan with the other six
        q = np.array(obs["qpos"][:7], float)
        if self.q_start is None:
            self.q_start = q.copy()
        k = self.latency + 8
        if self.latency_known and len(self.sent) > k:
            want = np.abs(self.sent[-k] - self.q_start)
            now = np.abs(self.sent[-1] - self.q_start)
            for j in range(7):
                if j not in self.stuck and want[j] > 0.12 and now[j] > 0.12 and abs(q[j] - self.q_start[j]) < 0.012:
                    self.stuck[j] = q[j]
                    print("joint", j, "appears stuck at", round(float(q[j]), 2))
        return np.r_[self.cmd, self.closure]

    def idle(self):
        while True:
            yield

    def send(self, q_true):
        cmd = q_true + self.bias
        cmd = np.clip(cmd, self.r.arm_lower, self.r.arm_upper)
        d = cmd - self.cmd
        # scale all joints together so the hand stays on the planned path
        self.cmd = self.cmd + d * min(1.0, self.max_step / max(np.abs(d).max(), 1e-9))

    def behind(self, q_true):
        cmd = np.clip(q_true + self.bias, self.r.arm_lower, self.r.arm_upper)
        return np.abs(cmd - self.cmd).max() > 1e-3

    def hold(self, n):
        for _ in range(n):
            yield

    def settle(self, tol=0.012, max_steps=30, min_steps=2):
        """Wait until the measured joints reach the last command."""
        min_steps = max(min_steps, self.latency + 2)
        prev = None
        still = 0
        for i in range(max_steps + self.latency):
            yield
            q = self.obs["qpos"][:7]
            err = np.abs(q - self.cmd)
            for j in self.stuck:
                err[j] = 0
            if prev is not None and np.max(np.abs(q - prev)) < 0.002:
                still += 1
            else:
                still = 0
            prev = q.copy()
            if i >= min_steps and (err.max() < tol or still >= 6):
                break

    def move(self, pos, psi=None, speed=0.3, wait=True, tol=0.012):
        """Straight-line Cartesian move of the grasp site."""
        pos = np.array(pos, float)
        psi = self.psi if psi is None else psi
        p0, psi0 = self.pos.copy(), self.psi
        dpsi = wrap(psi - psi0)
        dist = np.linalg.norm(pos - p0)
        wmax = 1.0 if self.closure > 0.6 else 1.8      # turn gently while carrying
        n = max(1, int(np.ceil(max(dist / (speed * 0.04), abs(dpsi) / (wmax * 0.04)))))
        q = self.cmd - self.bias
        for i in range(1, n + 1):
            s = i / n
            q, _ = self.ik(p0 + s * (pos - p0), rdes(psi0 + s * dpsi), q, 8)
            self.send(q)
            yield
            while self.behind(q):
                self.send(q)
                yield
        # finish exactly at the goal (also catches up with the rate limit)
        goal, e = self.solve(pos, psi, q)
        for _ in range(60):
            self.send(goal)
            if np.max(np.abs(np.clip(goal + self.bias, self.r.arm_lower, self.r.arm_upper) - self.cmd)) < 1e-3:
                break
            yield
        self.pos, self.psi = pos, psi
        if wait:
            yield from self.settle(tol=tol)

    # ------------------------------------------------------------ calibration
    def touch_spot(self):
        cubes = [self.cube(n)[:2] for n in self.obs["blocks"]]
        tgt = self.cube()[:2]
        bins = [np.array(v) for v in self.r.bin_xy.values()]
        z0 = self.table + TOUCH_START
        spots = []
        for x in np.arange(0.255, 0.311, 0.01):
            for y in np.arange(-0.36, -0.119, 0.01):
                th = np.array([x - 0.047, y])
                clear = min(np.linalg.norm(th - c) for c in cubes)
                if any(np.all(np.abs(th - b) < 0.11) for b in bins):
                    continue
                score = 30 * min(clear, 0.105) - 1.0 * np.linalg.norm(np.array([x, y]) - tgt) - 0.3 * abs(x - 0.27)
                spots.append((score, x, y))
        spots.sort(reverse=True)
        for score, x, y in spots[::3][:12]:
            q, e = self.solve([x, y, z0], 0.0, self.rest)
            q2, e2 = self.solve([x, y, z0 - 0.14], 0.0, q)
            if e + e2 < 0.012:
                return np.array([x, y]), q
        x, y = spots[0][1], spots[0][2]
        return np.array([x, y]), self.solve([x, y, z0], 0.0, self.rest)[0]

    def touch(self, first=True):
        """Lower the thumb onto the free table to measure the shoulder sensor bias."""
        spot, q_start = self.touch_spot()
        z0 = self.table + TOUCH_START
        if first:
            # free-space joint motion from the home pose
            q_hi, _ = self.solve([spot[0], spot[1], z0 + 0.03], 0.0, q_start)
            q0 = self.cmd - self.bias
            n = max(18, int(np.ceil(np.abs(q_hi - q0).max() / 0.055)))
            for i in range(1, n + 1):
                self.send(q0 + (q_hi - q0) * i / n)
                yield
            yield from self.settle()
            self.pos, _ = self.fk(q_hi)
            self.psi = 0.0
        else:
            yield from self.move([spot[0], spot[1], z0 + 0.03], 0.0, speed=0.5, wait=False)
        self.check_fingers()
        self.closure = 0.0
        yield from self.move([spot[0], spot[1], z0], 0.0, speed=0.25)
        yield from self.hold(3)
        dz = 0.0026 if self.latency == 0 else 0.0020
        q = self.cmd - self.bias
        errs = []
        hit = None
        for i in range(int(0.165 / dz)):
            p = np.array([spot[0], spot[1], z0 - dz * (i + 1)])
            q, _ = self.ik(p, rdes(0.0), q, 10)
            self.send(q)
            yield
            hand = self.obs["qpos"][7:]
            zm = self.lowest(self.obs["qpos"][:7], hand)
            zc = self.lowest(self.obs["arm_target"], hand)
            e = zm - zc
            # the thumb motors are weak: a yielding thumb also means contact
            bent = np.abs(np.asarray(hand[:3]) - np.array([0.0, 0.25, 0.0])).max() > 0.05
            if len(errs) >= 6 and (bent or e - np.median(errs[:12]) > 0.0045):
                hit = self.obs["qpos"].copy()
                break
            if i >= self.latency + 2:
                errs.append(e)
        if hit is None:
            print("touch: no contact")
        else:
            q_m, hand = hit[:7], hit[7:]
            e0 = np.eye(7)[0]
            goal = self.table - 0.0012
            b = 0.0
            for _ in range(8):
                f = self.lowest(q_m - b * e0, hand) - goal
                g = (self.lowest(q_m - (b + 0.01) * e0, hand) - goal - f) / 0.01
                if abs(g) < 0.03:
                    break
                b = float(np.clip(b - f / g, -0.22, 0.22))
            raw = b
            if abs(b) < 3.3 * DEG or abs(b) > 11.0 * DEG:   # huge value: touched something else
                b = 0.0
            elif abs(abs(b) - 8 * DEG) < 2.7 * DEG:
                b = np.sign(b) * 8 * DEG
            print("touch: raw bias %.2f deg -> %.2f (step %d)" % (raw / DEG, b / DEG, self.step))
            self.bias = b * e0
        # come straight back up from where the hand is
        cur, _ = self.fk(self.q_true())
        self.pos = np.array([cur[0], cur[1], cur[2]])
        self.psi = 0.0
        yield from self.move([cur[0], cur[1], self.table + 0.14], 0.0, speed=0.5, wait=False)

    def check_fingers(self):
        q = self.obs["qpos"][7:]
        idx, mid = abs(q[3]) + abs(q[4]), abs(q[5]) + abs(q[6])
        if self.closure > 0.2:
            self.index_limp = idx < 0.3 and mid > 0.5
            self.middle_limp = mid < 0.3 and idx > 0.5
            if self.index_limp or self.middle_limp:
                print("limp finger: index", self.index_limp, "middle", self.middle_limp)

    # ------------------------------------------------------------ pick & place
    def lateral_offset(self):
        if self.index_limp:
            return -0.013
        if self.middle_limp:
            return 0.013
        return 0.0

    def grasp_plan(self, attempt):
        cube = self.cube()
        yaw = self.cube_axis_yaw()
        others = [self.cube(n) for n in self.obs["blocks"] if n != self.target]
        cands = []
        for k in (0, -1, 1):
            psi = yaw + k * np.pi / 2
            if not -2.1 < psi < 1.9:
                continue
            R = rdes(psi)
            off = self.lateral_offset()
            pos = cube + np.array([0, 0, 0.006]) - R[:, 2] * off + R[:, 0] * GRASP_X
            q, e = self.solve(pos, psi, self.cmd - self.bias)
            q2, e2 = self.solve(pos + [0, 0, 0.08], psi, q)
            pen = 0.0
            for (lx, lz, w) in ((-0.048, 0.0, 1.0), (-0.08, 0.0, 0.5), (0.04, 0.028, 0.5), (0.04, -0.028, 0.5),
                                (0.085, 0.028, 0.3), (0.085, -0.028, 0.3)):
                pt = pos + R[:, 0] * lx + R[:, 2] * lz
                for o in others:
                    dist = np.linalg.norm(pt[:2] - o[:2])
                    if o[2] < self.table + 0.06:
                        pen += w * max(0.0, 0.055 - dist) / 0.055
            # finger tips sweep down and forward while curling: keep them off the bin walls
            hit = 0.0
            for lx, ly in ((0.105, -0.042), (0.097, -0.026), (0.087, -0.014), (0.072, -0.004)):
                for lz in (-0.035, 0.035):
                    pt = pos + R[:, 0] * lx + R[:, 2] * lz
                    for b in self.r.bin_xy.values():
                        depth = 0.072 - max(abs(pt[0] - b[0]), abs(pt[1] - b[1]))
                        if depth > 0 and pos[2] - ly < self.table + self.r.bin_wall_height + 0.012:
                            hit = max(hit, min(1.0, depth / 0.015))
            score = pen * 3 + 2.0 * hit + (e + e2) * 60 + 0.25 * abs(psi)
            cands.append((score, psi, pos, e + e2, hit))
        cands.sort(key=lambda c: c[0])
        # later attempts also try the second best orientation
        c = cands[0]
        if attempt % 3 == 2 and len(cands) > 1 and cands[1][3] < 0.015:
            c = cands[1]
        # if the curling fingers would still catch a bin wall, grasp a little higher
        self.raise_z = 0.013 * c[4]
        return c[1], c[2] + np.array([0, 0, self.raise_z])

    def pick(self, attempt):
        # extra search offsets (x, y, z) for retries
        search = [(0, 0, 0), (0, 0, 0), (0, 0, -0.005), (0, 0, 0), (0.02, 0, 0), (-0.02, 0, 0),
                  (0, 0.02, 0), (0, -0.02, 0), (0, 0, 0.02), (0, 0, -0.012)]
        off = np.array(search[attempt % len(search)], float)
        self.closure = 0.0
        if self.pos[2] < self.table + 0.11:
            yield from self.move([self.pos[0], self.pos[1], self.table + 0.14], speed=0.4, wait=False)
        psi, pos = self.grasp_plan(attempt)
        pos = pos + off
        hover = max(self.pos[2], self.table + 0.13)
        yield from self.move([pos[0], pos[1], hover], psi, speed=0.55, wait=False)
        yield from self.move(pos + [0, 0, 0.075], speed=0.35, tol=0.02)
        # refresh the cube position before the final descent
        fresh = self.cube()
        R = rdes(psi)
        pos = fresh + np.array([0, 0, 0.006 + self.raise_z]) - R[:, 2] * self.lateral_offset() + R[:, 0] * GRASP_X + off
        yield from self.move(pos, speed=0.18, tol=0.008)
        err, _ = self.fk(self.q_true())
        print("at grasp: site err", np.round(err - pos, 3), "cube", np.round(self.cube(), 3), "psi %.0f step %d" % (psi / DEG, self.step))
        n = 18
        for i in range(n):
            self.closure = min(1.0, (i + 1) / n)
            yield
        yield from self.hold(8 + self.latency)
        z_before = self.cube()[2]
        yield from self.move([pos[0], pos[1], self.table + 0.15], speed=0.25, tol=0.02)
        ok = self.holding()
        print("lift ok" if ok else "lift FAILED", np.round(self.cube(), 3), "z before %.3f step %d" % (z_before, self.step))
        return ok

    def holding(self):
        c = self.cube()
        p, _ = self.fk(self.q_true())
        return c[2] > self.table + self.half + 0.035 and np.linalg.norm(c - p) < 0.11

    def place(self):
        zc = self.table + 0.16
        goal = np.array([self.bin[0], self.bin[1], zc])
        # where the cube sits relative to the commanded site position
        rel = self.cube() - self.pos
        best = None
        for p in (self.psi, float(np.clip(self.psi, -0.5, 0.5)), 0.0, 0.5, -0.5):
            _, e = self.solve(goal + [0, 0, 0.02], p, self.cmd - self.bias)
            _, e2 = self.solve(goal - [0, 0, 0.06], p, self.cmd - self.bias)
            score = e + e2 + 0.003 * abs(wrap(p - self.psi))
            if best is None or score < best[0] - 0.001:
                best = (score, p)
        psi_new = best[1]
        dpsi = wrap(psi_new - self.psi)
        c, s = np.cos(dpsi), np.sin(dpsi)
        rel = np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1], rel[2]])
        site = goal - np.clip(rel, -0.12, 0.12)
        site[2] = max(site[2], self.table + 0.14)
        yield from self.move([self.pos[0], self.pos[1], max(self.pos[2], site[2])], speed=0.3, wait=False)
        yield from self.move(site, psi_new, speed=0.35, tol=0.02)
        for level, z in enumerate((self.table + 0.14, self.table + 0.083)):
            for it in range(3):
                if not self.holding() and not (self.cube()[2] > self.table + 0.06):
                    print("lost cube in transport", np.round(self.cube(), 3))
                    return False
                c = self.cube()
                err = np.array([self.bin[0], self.bin[1], z]) - c
                if np.abs(err[:2]).max() < 0.012 and abs(err[2]) < 0.012:
                    break
                new = self.pos + np.clip(err, -0.09, 0.09)
                yield from self.move(new, speed=0.25 if level == 0 else 0.15, tol=0.01)
            c = self.cube()
            h = self.r.bin_inner_half_size
            if np.abs(c[:2] - self.bin).max() > h - 0.01:
                print("cannot get cube over bin", np.round(c, 3))
        print("release at cube", np.round(self.cube(), 3), "step", self.step)
        for i in range(8):
            self.closure = max(0.0, self.closure - 0.13)
            yield
        self.closure = 0.0
        yield from self.hold(6 + self.latency)
        yield from self.move(self.pos + [0, 0, 0.09], speed=0.3, tol=0.02)
        yield from self.hold(15)
        return True

    def script(self):
        p, R = self.fk(self.cmd)
        self.pos = p
        self.psi = float(np.arctan2(R[1, 0], R[0, 0]))
        self.closure = 0.35   # finger test while moving
        yield from self.touch()
        attempt = 0
        while True:
            if self.in_bin():
                self.closure = 0.0
                if self.pos[2] < self.table + 0.14:
                    yield from self.move([self.pos[0], self.pos[1], self.table + 0.16], speed=0.3, wait=False)
                yield from self.hold(15)
                if self.in_bin():
                    yield from self.hold(10)
                    continue
            if attempt == 2:
                yield from self.move([self.pos[0], self.pos[1], self.table + 0.16], speed=0.4, wait=False)
                self.closure = 0.0
                yield from self.touch(first=False)
            elif attempt >= 4 and attempt % 2 == 0:
                hyp = [0.0, 8 * DEG, -8 * DEG]
                self.bias = np.zeros(7)
                self.bias[0] = hyp[(attempt // 2) % 3]
                self.pos, _ = self.fk(self.cmd - self.bias)
                print("try shoulder bias", self.bias[0] / DEG)
            ok = yield from self.pick(attempt)
            attempt += 1
            if ok:
                yield from self.place()
            else:
                self.closure = 0.0
                yield from self.hold(4 + self.latency)
                yield from self.move([self.pos[0], self.pos[1], self.table + 0.14], speed=0.3, wait=False)
