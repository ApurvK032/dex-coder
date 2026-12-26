import numpy as np
import mujoco

FAULT_DELTA = np.radians(8.0)
DT = 0.04
UP = np.array([0.0, 0.0, 1.0])


def R_of(psi, th=0.0):
    """Hand frame: x = fingers (heading psi, pitched down th), y = out of palm (down)."""
    x = np.array([np.cos(th) * np.cos(psi), np.cos(th) * np.sin(psi), -np.sin(th)])
    y = np.array([-np.sin(th) * np.cos(psi), -np.sin(th) * np.sin(psi), -np.cos(th)])
    return np.column_stack([x, y, np.cross(x, y)])


def quat_mat(q):
    m = np.zeros(9)
    q = np.asarray(q, float)
    mujoco.mju_quat2Mat(m, q / np.linalg.norm(q))
    return m.reshape(3, 3)


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def expm(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, v / a, a)
    return quat_mat(q)


class Controller:
    # grasp pose relative to the cube: forward, up (m), finger pitch (rad)
    g_ox, g_oy, g_tilt = 0.006, 0.012, 0.0

    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.delta = np.zeros(7)          # q_true = q_reported + delta
        self.q_cmd = np.array(robot.home_arm, float)
        self.closure = 0.0
        # preferred posture: elbow out, clear of the torso
        self.ref = np.array([0.3, -1.1, 0.0, 0.6, 0.0, 0.0, 0.0])
        self.sent = []
        self.arm_hist = []
        self.delay = 0
        self.delay_known = False
        self.odd_estimate = None
        self.bad_psi = []
        self.limp_index = False
        self.limp_middle = False
        self.obs = None
        self.top = task["target"]
        self.bottom = task["destination"]
        # hand geometry (collision meshes) for the lowest point of the hand
        self.hand_geoms = []
        for g in range(self.m.ngeom):
            name = self.m.body(self.m.geom_bodyid[g]).name
            if (name.startswith("right_hand") or name.startswith("right_wrist")) and \
                    (self.m.geom_contype[g] or self.m.geom_conaffinity[g]):
                did = self.m.geom_dataid[g]
                if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and did >= 0:
                    a, n = self.m.mesh_vertadr[did], self.m.mesh_vertnum[did]
                    self.hand_geoms.append((g, np.array(self.m.mesh_vert[a:a + n], float)))
        self.gen = self.policy()
        next(self.gen)

    # ------------------------------------------------------------ interface
    def act(self, obs):
        self.obs = obs
        self.track_delay(obs)
        try:
            action = self.gen.send(obs)
        except Exception as exc:            # never fail on a bug: restart the task logic
            print("policy error", repr(exc))
            self.gen = self.policy()
            next(self.gen)
            action = np.r_[self.q_cmd, self.closure]
        self.sent.append(np.array(action[:7]))
        return action

    def track_delay(self, obs):
        if self.delay_known or not self.sent:
            return
        self.arm_hist.append(np.array(obs["arm_target"], float))
        moved = np.abs(self.arm_hist[-1] - self.r.home_arm).max()
        n = len(self.arm_hist)
        if moved > 0.12 or n > 40:
            errs = []
            home = np.array(self.r.home_arm, float)
            for D in range(0, 20):
                e = 0.0
                for i, a in enumerate(self.arm_hist):
                    j = i - D
                    ref = self.sent[j] if j >= 0 else home
                    e += np.sum((a - ref) ** 2)
                errs.append(e)
            self.delay = int(np.argmin(errs))
            self.delay_known = True
            print("delay steps", self.delay)

    # ------------------------------------------------------------ kinematics
    def fk(self, q_true, hand_q=None):
        d = self.d
        d.qpos[:] = self.m.qpos0
        d.qpos[self.r.arm_qpos_adr] = q_true
        if hand_q is not None:
            d.qpos[self.r.hand_qpos_adr] = hand_q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def lowest_z(self, q_true, hand_q):
        self.fk(q_true, hand_q)
        z = 10.0
        for g, v in self.hand_geoms:
            R = self.d.geom_xmat[g].reshape(3, 3)
            z = min(z, self.d.geom_xpos[g][2] + (v @ R[2]).min())
        return z

    def self_collides(self, q_true):
        self.fk(q_true)
        mujoco.mj_collision(self.m, self.d)
        for k in range(self.d.ncon):
            c = self.d.contact[k]
            a = self.m.body(self.m.geom_bodyid[c.geom1]).name
            b = self.m.body(self.m.geom_bodyid[c.geom2]).name
            if ("torso" in a and b.startswith("right")) or ("torso" in b and a.startswith("right")):
                return True
        return False

    def solve_goal(self, pos, R):
        """IK from several seeds; returns (cost, q), preferring collision-free."""
        best = None
        for seed in (self.q_cmd + self.delta, self.ref, np.array(self.r.home_arm) + self.delta):
            q = self.ik(pos, R, seed, 80, null=0.05)
            p, Rc = self.fk(q)
            cost = np.linalg.norm(pos - p) + 0.1 * np.linalg.norm(rotvec(R @ Rc.T))
            if self.self_collides(q):
                cost += 0.05
            if best is None or cost < best[0] - 0.002:
                best = (cost, q)
            if best[0] < 0.004:
                break
        return best

    def transit(self, pos, R, closure=None, speed=1.3):
        """Joint-space move between two poses high above the table."""
        q0 = self.q_cmd + self.delta
        # straight Cartesian line (joint-space paths can dip towards the cubes)
        p0, R0 = self.fk(q0)
        w = rotvec(R @ R0.T)
        n = max(1, int(np.ceil(max(np.linalg.norm(pos - p0) / (0.3 * DT),
                                   np.linalg.norm(w) / (2.0 * DT)))))
        path, q = [], q0
        for i in range(1, n + 1):
            u = i / n
            q = self.ik(p0 + (pos - p0) * u, expm(w * u) @ R0, q, iters=8, null=0.006)
            path.append(q)
        q = self.ik(pos, R, q, iters=25)
        path.append(q)
        p_end = self.fk(q)[0]
        if np.linalg.norm(p_end - pos) > 0.008 or self.self_collides(q):
            # fall back to a joint-space move to the best goal posture
            q_goal = self.solve_goal(pos, R)[1]
            n = max(1, int(np.ceil(np.abs(q_goal - q0).max() / (speed * DT))))
            path = [q0 + (q_goal - q0) * i / n for i in range(1, n + 1)]
            hand_q = np.array(self.obs["qpos"][7:], float)
            floor = self.table_z() + 0.11
            if min(self.lowest_z(x, hand_q) for x in path[::2]) < floor:
                mid = 0.5 * (p0 + pos)
                mid[2] = max(p0[2], pos[2]) + 0.07
                q_mid = self.solve_goal(mid, R)[1]
                path = []
                for a, b in ((q0, q_mid), (q_mid, q_goal)):
                    n = max(1, int(np.ceil(np.abs(b - a).max() / (speed * DT))))
                    path += [a + (b - a) * i / n for i in range(1, n + 1)]
        c0 = self.closure
        for i, q in enumerate(path):
            if closure is not None:
                self.closure = c0 + (closure - c0) * (i + 1) / len(path)
            self.q_cmd = self.q_cmd + np.clip(q - self.delta - self.q_cmd, -0.075, 0.075)
            yield from self.emit()
        for _ in range(30):
            diff = path[-1] - self.delta - self.q_cmd
            if np.abs(diff).max() < 1e-4:
                break
            self.q_cmd = self.q_cmd + np.clip(diff, -0.075, 0.075)
            yield from self.emit()

    def rise(self, z):
        p, R = self.fk(self.q_cmd + self.delta)
        if p[2] < z - 0.005:
            yield from self.move(np.array([p[0], p[1], z]), R, speed=0.25)

    def ik(self, pos, R, q0, iters=25, null=0.0):
        """IK that keeps the elbow away from the torso when the pose allows it."""
        q = self.ik_capped(pos, R, q0, iters, null, max(-0.15, float(q0[1])))
        p, Rc = self.fk(q)
        err = np.linalg.norm(pos - p) + 0.1 * np.linalg.norm(rotvec(R @ Rc.T))
        if err > 0.006:
            q2 = self.ik_capped(pos, R, q0, iters, null, 0.6)
            p, Rc = self.fk(q2)
            if np.linalg.norm(pos - p) + 0.1 * np.linalg.norm(rotvec(R @ Rc.T)) < err - 0.002:
                q = q2
        return q

    def ik_capped(self, pos, R, q0, iters, null, roll_cap):
        r = self.r
        lo = r.arm_lower + self.delta + 0.01
        hi = r.arm_upper + self.delta - 0.01
        hi[1] = min(hi[1], roll_cap)
        q = np.clip(q0, lo, hi)
        ref = self.ref
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for it in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 3e-3 and (null == 0 or it > 40):
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, r.arm_dof_adr], 0.3 * jr[:, r.arm_dof_adr]])
            e = np.r_[ep, 0.3 * er]
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (null * (ref - q))
            q = np.clip(q + np.clip(dq, -0.3, 0.3), lo, hi)
        return q

    # ------------------------------------------------------------ observations
    def cube(self, name):
        return np.array(self.obs["blocks"][name]["pos"], float)

    def cube_R(self, name):
        return quat_mat(self.obs["blocks"][name]["quat"])

    def cube_yaw(self, name):
        R = self.cube_R(name)
        i = int(np.argmin(np.abs(R[2])))
        return np.arctan2(R[1, i], R[0, i])

    def table_z(self):
        zs = [self.obs["blocks"][n]["pos"][2] for n in self.obs["blocks"]]
        z = min(zs) - self.r.block_half_size
        if abs(z - self.r.table_height) > 0.02:
            z = self.r.table_height
        return z

    def site_true(self):
        return self.fk(np.array(self.obs["qpos"][:7]) + self.delta)

    # ------------------------------------------------------------ primitives
    def emit(self):
        obs = yield np.r_[self.q_cmd, np.clip(self.closure, 0, 1)]
        return obs

    def wait(self, n):
        for _ in range(n):
            yield from self.emit()

    def settle(self, extra=5):
        yield from self.wait(self.delay + extra)

    def move(self, p1, R1, speed=0.3, wspeed=2.0, closure=None):
        """Straight-line Cartesian move (true frame) from the commanded pose."""
        q_true = self.q_cmd + self.delta
        p0, R0 = self.fk(q_true)
        w = rotvec(R1 @ R0.T)
        n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / (speed * DT),
                                   np.linalg.norm(w) / (wspeed * DT)))))
        c0 = self.closure
        q = q_true
        n = int(n * 1.25) + 2            # eased profile: no jerks on a held cube
        for i in range(1, n + 1):
            u = i / n
            a = 0.2
            s = (u * u / (2 * a) if u < a else
                 1 - a - (1 - u) ** 2 / (2 * a) if u > 1 - a else u - a / 2) / (1 - a)
            q = self.ik(p0 + (p1 - p0) * s, expm(w * s) @ R0, q)
            if closure is not None:
                self.closure = c0 + (closure - c0) * s
            self.q_cmd = self.q_cmd + np.clip(q - self.delta - self.q_cmd, -0.075, 0.075)
            yield from self.emit()
        for _ in range(30):
            diff = q - self.delta - self.q_cmd
            if np.abs(diff).max() < 1e-4:
                break
            self.q_cmd = self.q_cmd + np.clip(diff, -0.075, 0.075)
            yield from self.emit()

    def ramp_closure(self, c1, n):
        c0 = self.closure
        for i in range(1, n + 1):
            self.closure = c0 + (c1 - c0) * i / n
            yield from self.emit()

    # ------------------------------------------------------------ calibration
    def check_fingers(self):
        if abs(self.obs["closure"] - 0.75) > 0.03:
            return
        h = np.array(self.obs["qpos"][7:], float)
        self.limp_index = abs(h[3] - 1.5) > 0.5 and abs(h[5] - 1.5) < 0.5
        self.limp_middle = abs(h[5] - 1.5) > 0.5 and abs(h[3] - 1.5) < 0.5
        if self.limp_index or self.limp_middle:
            print("limp finger: index", self.limp_index, "middle", self.limp_middle)

    def probe_points(self):
        cubes = [self.cube(n)[:2] for n in self.obs["blocks"]]
        tgt = self.cube(self.top)[:2]
        bins = [np.array(v) for v in self.r.bin_xy.values()]
        cands = []
        # A wrong shoulder sensor shifts the real hand by ~4.5 cm along x, so
        # stay well inside the table and judge clearances with that shift.
        for x in np.arange(0.215, 0.301, 0.015):
            for y in np.arange(-0.36, -0.069, 0.015):
                p = np.array([x, y])
                dc = min(np.linalg.norm(p + np.array([s, 0.0]) - c)
                         for c in cubes for s in (-0.045, 0.0, 0.045))
                if any(np.all(np.abs(p - b) < 0.118) for b in bins):
                    continue
                score = max(0.0, 0.085 - dc) * 30 + np.linalg.norm(p - tgt)
                cands.append((score, x, y))
        cands.sort()
        out = []
        R = R_of(np.radians(-15))
        for _, x, y in cands:
            p = np.array([x, y])
            if not all(np.linalg.norm(p - o) > 0.05 for o in out):
                continue
            xy = p + 0.055 * R[:2, 0]
            cost = self.solve_goal(np.array([xy[0], xy[1], self.table_z() + 0.035]), R)[0]
            if cost < 0.008:
                out.append(p)
            if len(out) >= 3:
                break
        return out or [np.array([0.24, -0.25])]

    def calibrate(self, point, check=True):
        """Lower the thumb tip onto a free spot of the table; solve for the
        shoulder pitch sensor offset. Returns True if a valid estimate was made."""
        psi = np.radians(-15)
        R = R_of(psi)
        hx = R[:, 0]
        table = self.table_z()
        xy = point + 0.055 * hx[:2]
        hand_q = np.array(self.obs["qpos"][7:], float)
        hand_q[:] = [0, 0.25, 0, 0, 0, 0, 0]
        guess = np.array([xy[0], xy[1], table + 0.05])
        q = self.solve_goal(guess, R)[1]
        height = guess[2] - self.lowest_z(q, hand_q)   # site above the lowest point
        high = np.array([xy[0], xy[1], table + height + 0.055])
        yield from self.rise(table + 0.18)
        yield from self.transit(high + 0.03 * UP, R, closure=0.75 if check else 0.0)
        if check:
            yield from self.ramp_closure(0.75, 3)
            yield from self.settle(7)
            self.check_fingers()
            yield from self.ramp_closure(0.0, 8)
        yield from self.move(high, R, speed=0.15)
        yield from self.settle(6)
        start = {n: self.cube(n) for n in self.obs["blocks"]}

        speed = 0.06 if self.delay <= 2 else 0.035
        n = int(0.125 / (speed * DT))
        hits = 0
        contact_q = None
        q = self.q_cmd + self.delta
        # first-order servo model of the lag, fitted while still in the air
        lags = np.linspace(0.0, 0.9, 19)
        pred = np.zeros((len(lags), 7))
        score = np.zeros((len(lags), 7))
        prev = np.array(self.obs["arm_target"], float)
        base = []
        trace = self.trace = []
        for i in range(1, n + self.delay + 6):
            z = high[2] - min(i, n) * speed * DT
            q = self.ik(np.array([xy[0], xy[1], z]), R, q)
            self.q_cmd = self.q_cmd + np.clip(q - self.delta - self.q_cmd, -0.075, 0.075)
            yield from self.emit()
            meas = np.array(self.obs["qpos"][:7], float)
            tgt = np.array(self.obs["arm_target"], float)
            pred = lags[:, None] * (pred + (prev - tgt))
            prev = tgt
            if i <= self.delay + 9:
                score += (pred - (meas - tgt)) ** 2
            best = np.argmin(score, axis=0)
            h = (self.fk(meas + self.delta)[0][2]
                 - self.fk(tgt + pred[best, np.arange(7)] + self.delta)[0][2])
            trace.append((i, round(float(h) * 1000, 2), round(float(self.fk(meas + self.delta)[0][2]), 4)))
            if i <= self.delay + 6:
                continue
            ref_h = np.median(base[-12:]) if len(base) >= 3 else 0.0
            noise = float(np.std(base[-20:])) if len(base) >= 6 else 0.0
            if h - ref_h > max(0.0018, 4.0 * noise):
                hits += 1
                if hits == 1:
                    contact_q = meas
                if hits >= 2:
                    break
            else:
                hits = 0
                base.append(h)
        found = hits >= 2
        if found:
            print("probe contact step", i, "height error",
                  round(float(self.lowest_z(contact_q + self.delta, self.obs["qpos"][7:]) - table), 4))
        meas_hand = np.array(self.obs["qpos"][7:], float)
        moved = max(np.linalg.norm(self.cube(n) - start[n]) for n in start)
        # back up
        p_now = self.fk(self.q_cmd + self.delta)[0]
        if found:
            p_c = self.fk(contact_q + self.delta)[0]
            yield from self.move(np.array([p_now[0], p_now[1], p_c[2] + 0.05]), R, speed=0.25)
        else:
            print("probe: no contact")
            yield from self.move(high, R, speed=0.25)
        if not found or moved > 0.006:
            print("probe failed, cube moved", moved)
            return False
        # solve lowest_z(contact_q + d * e0) = table
        e0 = np.eye(7)[0]
        d = 0.0
        for _ in range(8):
            f = self.lowest_z(contact_q + d * e0, meas_hand) - table
            g = (self.lowest_z(contact_q + (d + 0.01) * e0, meas_hand) - table - f) / 0.01
            if abs(g) < 0.03:
                break
            d = float(np.clip(d - f / g, -0.3, 0.3))
        print("probe: shoulder offset estimate deg", np.degrees(d))
        if abs(d) > np.radians(13):
            return False
        if abs(d) < np.radians(3.0):
            d = 0.0
        elif abs(abs(d) - FAULT_DELTA) < np.radians(2.0):
            d = float(np.sign(d)) * FAULT_DELTA
        else:
            # unexpected value: only believe it if a second probe agrees
            prev = self.odd_estimate
            self.odd_estimate = d
            if prev is None or abs(prev - d) > np.radians(1.5):
                return False
            d = 0.5 * (prev + d)
        new = np.zeros(7)
        new[0] = d
        # keep the commanded pose the same, only its interpretation changes
        self.delta = new
        return True

    # ------------------------------------------------------------ grasp
    def grasp_yaw(self):
        c = self.cube(self.top)
        yaw = self.cube_yaw(self.top)
        base = (yaw + np.radians(60)) % (np.pi / 2) - np.radians(60)
        others = [self.cube(n) for n in self.obs["blocks"] if n != self.top]
        best = None
        for k in (0, 1, -1, 2):
            psi = base + k * np.pi / 2
            hx = np.array([np.cos(psi), np.sin(psi)])
            hz = np.array([-np.sin(psi), np.cos(psi)])
            thumb = c[:2] - 0.05 * hx
            pts = [thumb, c[:2] + 0.05 * hx + 0.028 * hz, c[:2] + 0.05 * hx - 0.028 * hz,
                   c[:2] + 0.075 * hx + 0.028 * hz, c[:2] + 0.075 * hx - 0.028 * hz]
            clear = 1.0
            for o in others:
                if o[2] > c[2] + 0.1:
                    continue
                clear = min(clear, min(np.linalg.norm(p - o[:2]) for p in pts))
            R = R_of(psi)
            err = self.solve_goal(np.array([c[0], c[1], c[2] + 0.015]), R)[0]
            err += self.solve_goal(np.array([c[0], c[1], c[2] + 0.1]), R)[0]
            # keep the reaching fingers and the thumb off the bin walls
            reach = [c[:2] + 0.09 * hx + 0.028 * hz, c[:2] + 0.09 * hx - 0.028 * hz,
                     c[:2] + 0.06 * hx, thumb]
            half = self.r.bin_inner_half_size + self.r.bin_wall_thickness + 0.012
            poke = 0.0
            for b in self.r.bin_xy.values():
                for pt in reach:
                    poke = max(poke, float(np.min(half - np.abs(pt - np.array(b)))))
            cost = (err * 40 + max(0.0, 0.055 - clear) * 100 + max(0.0, poke) * 120
                    + (0.5 if clear < 0.045 else 0.0) + (0.5 if poke > 0 else 0.0)
                    + abs(psi - np.radians(-15)) * 0.25)
            cost += sum(1.0 for bad in self.bad_psi if abs(psi - bad) < np.radians(15))
            if best is None or cost < best[0]:
                best = (cost, psi)
        return best[1]

    def average_cube(self, name, n=4):
        ps = []
        for _ in range(n):
            yield from self.emit()
            ps.append(self.cube(name))
        return np.mean(ps, axis=0)

    def grasp(self, attempt):
        psi = self.grasp_yaw()
        R = R_of(psi, self.g_tilt)
        hx, hz = R_of(psi)[:, 0], R[:, 2]
        oz = [0.0, 0.0, 0.008, -0.008][attempt % 4]
        if self.limp_index:
            oz += 0.013
        if self.limp_middle:
            oz -= 0.013
        off = self.g_ox * hx + oz * hz + self.g_oy * UP
        c = self.cube(self.top)
        # rise first if low, then travel above the cube
        yield from self.rise(c[2] + 0.115)
        yield from self.transit(c + off + 0.11 * UP, R, closure=0.25)
        yield from self.move(c + off + 0.085 * UP, R, speed=0.15)
        yield from self.settle(3)
        c = yield from self.average_cube(self.top)
        yield from self.move(c + off + 0.035 * UP, R, speed=0.2)
        yield from self.move(c + off, R, speed=0.1)
        yield from self.settle(5)
        z0 = self.cube(self.top)[2]
        yield from self.ramp_closure(1.0, 16)
        yield from self.settle(5)
        p = self.fk(self.q_cmd + self.delta)[0]
        yield from self.move(p + 0.05 * UP, R, speed=0.15)
        yield from self.settle(3)
        ok = self.cube(self.top)[2] > z0 + 0.03
        tilt = np.degrees(np.arccos(min(1.0, np.abs(self.cube_R(self.top)[2]).max())))
        if ok and tilt > 25 and attempt < 2:
            # a lopsided grip (one finger missed): set it back and try another way
            print("lopsided grasp, tilt", tilt)
            yield from self.move(p, R, speed=0.15)
            yield from self.settle(3)
            ok = False
        if not ok:
            self.bad_psi.append(psi)
        print("grasp attempt", attempt, "ok", ok, "t", self.obs["t"])
        return ok, R

    # ------------------------------------------------------------ placing
    def holding(self):
        p = self.site_true()[0]
        return np.linalg.norm(self.cube(self.top) - p) < 0.07

    def correct(self, goal, R, level=True):
        """New hand pose that puts the held cube at goal, based on its observed pose."""
        ps, Rs = [], []
        for _ in range(3):
            yield from self.emit()
            ps.append(self.cube(self.top))
        c = np.mean(ps, axis=0)
        p_site, R_site = self.site_true()
        p_cmd, R_cmd = self.fk(self.q_cmd + self.delta)
        rel = c - p_cmd
        Rc = self.cube_R(self.top)
        i = int(np.argmax(np.abs(Rc[2])))
        up = Rc[:, i] * np.sign(Rc[2, i])
        axis = np.cross(up, UP)
        s = np.linalg.norm(axis)
        ang = np.arcsin(min(1.0, s))
        Q = np.eye(3)
        if level and s > 1e-4 and ang > np.radians(0.8):
            # only level as far as the arm can actually follow
            for part in (1.0, 0.6, 0.3):
                Qp = expm(axis / s * min(ang, np.radians(35)) * part)
                pos, Rn = goal - Qp @ rel, Qp @ R_cmd
                qn = self.ik(pos, Rn, self.q_cmd + self.delta, 40)
                p, Rc = self.fk(qn)
                if (np.linalg.norm(pos - p) < 0.004 and
                        np.linalg.norm(rotvec(Rn @ Rc.T)) < 0.05 and
                        np.abs(qn - self.q_cmd - self.delta).max() < 1.0):
                    Q = Qp
                    break
        return goal - Q @ rel, Q @ R_cmd, c

    def place(self, R):
        half = self.r.block_half_size
        dest = self.cube(self.bottom)
        c = self.cube(self.top)
        p = self.fk(self.q_cmd + self.delta)[0]
        # lift so the cube clears everything, then travel
        high_z = dest[2] + 2 * half + 0.045
        yield from self.move(p + max(0.0, high_z - c[2]) * UP, R, speed=0.25)
        c = self.cube(self.top)
        p = self.fk(self.q_cmd + self.delta)[0]
        rel = c - p
        goal = np.array([dest[0], dest[1], high_z])
        # the hand heading is free: pick one that reaches the destination well
        best = None
        for dpsi in (0, -30, 30, -60, 60, -90, 90, -135, 135):
            Rz = expm(UP * np.radians(dpsi))
            Rp = Rz @ R
            target = goal - Rz @ rel
            cost = max(self.solve_goal(target, Rp)[0],
                       self.solve_goal(target - 0.045 * UP, Rp)[0])
            cost += 0.0001 * abs(dpsi) / 30.0
            if best is None or cost < best[0]:
                best = (cost, Rp, target)
            if cost < 0.004:
                break
        R = best[1]
        yield from self.move(best[2], R, speed=0.3)
        yield from self.settle(4)
        if not self.holding():
            return False
        for it in range(3):
            if not self.holding():
                return False
            dest = self.cube(self.bottom)
            goal = np.array([dest[0], dest[1], dest[2] + 2 * half + 0.03])
            p1, R, c = yield from self.correct(goal, R)
            if it > 0 and np.linalg.norm(c - goal) < 0.005:
                break
            yield from self.move(p1, R, speed=0.15, wspeed=0.8)
            yield from self.settle(4)
        if not self.holding():
            return False
        # close approach, correct again, final set-down
        dest = self.cube(self.bottom)
        goal = np.array([dest[0], dest[1], dest[2] + 2 * half + 0.008])
        p1, R, _ = yield from self.correct(goal, R)
        yield from self.move(p1, R, speed=0.08, wspeed=0.6)
        yield from self.settle(4)
        for it in range(3):
            if not self.holding():
                return False
            dest = self.cube(self.bottom)
            # height at which the lowest corner of the held cube just touches
            drop = half * np.abs(self.cube_R(self.top)[2]).sum()
            goal = np.array([dest[0], dest[1], dest[2] + half + drop - 0.0007])
            p1, R, c = yield from self.correct(goal, R)
            if np.linalg.norm(c[:2] - goal[:2]) > 0.007:
                p2 = p1 + 0.012 * UP
                yield from self.move(p2, R, speed=0.05)
                yield from self.settle(4)
                p1, R, c = yield from self.correct(goal, R)
            yield from self.move(p1, R, speed=0.04, wspeed=0.4)
            yield from self.settle(4)
            drop = half * np.abs(self.cube_R(self.top)[2]).sum()
            gap = self.cube(self.top)[2] - drop - (self.cube(self.bottom)[2] + half)
            if gap < 0.0015:
                break
        print("set down, t", self.obs["t"], "err",
              np.round(self.cube(self.top) - self.cube(self.bottom), 4))
        return True

    def release(self, R):
        # open all at once: a slow ramp frees the thumb first and lets the still
        # loaded fingers sweep the cube off
        self.closure = 0.0
        yield from self.settle(8)
        p, R = self.fk(self.q_cmd + self.delta)
        back = -R[:, 0] * np.r_[1, 1, 0]
        back = back / np.linalg.norm(back)
        yield from self.move(p + 0.012 * back + 0.004 * UP, R, speed=0.05)
        yield from self.move(p + 0.016 * back + 0.075 * UP, R, speed=0.12)
        yield from self.settle(20)

    def stacked(self):
        a, b = self.cube(self.top), self.cube(self.bottom)
        return (np.linalg.norm(a[:2] - b[:2]) < 0.019 and
                abs(a[2] - b[2] - 2 * self.r.block_half_size) < 0.009)

    # ------------------------------------------------------------ policy
    def policy(self):
        yield
        pts = self.probe_points()
        for k, pt in enumerate(pts):
            ok = yield from self.calibrate(pt, check=(k == 0))
            if ok:
                break
        attempt = 0
        while True:
            if self.cube(self.top)[2] < self.table_z() - 0.05:
                yield from self.wait(1000)
            ok, R = yield from self.grasp(attempt)
            attempt += 1
            if ok:
                placed = yield from self.place(R)
                if placed:
                    yield from self.release(R)
                    if self.stacked():
                        print("done, t", self.obs["t"])
                        while self.stacked():
                            yield from self.emit()
                    print("not stacked, retrying")
                    continue
            # failed: open and go up
            yield from self.ramp_closure(0.0, 10)
            p, R = self.fk(self.q_cmd + self.delta)
            yield from self.move(p + 0.08 * UP, R, speed=0.2)
            if attempt == 2:
                for pt in self.probe_points():
                    ok2 = yield from self.calibrate(pt, check=False)
                    if ok2:
                        break
