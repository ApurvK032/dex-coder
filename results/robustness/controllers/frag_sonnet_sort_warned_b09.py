import numpy as np
import mujoco

TABLE_Z = 0.78
ARM_N = 7


def rot_top(yaw, tilt=0.0):
    """Palm-down grasp frame: x = fingers (heading yaw), y = down, z = left of heading."""
    x = np.array([np.cos(yaw) * np.cos(tilt), np.sin(yaw) * np.cos(tilt), -np.sin(tilt)])
    y = np.array([0.0, 0.0, -1.0]) + x * x[2]
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])


def log_rot(R):
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return ang * w / (2 * np.sin(ang) + 1e-12)


def exp_rot(w):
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
        self.qadr = np.array(robot.arm_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower, float)
        self.hi = np.array(robot.arm_upper, float)
        self.dt = robot.control_dt
        self.b = np.zeros(ARM_N)            # estimated sensor offsets (reading - true)
        self.stuck = np.zeros(ARM_N, bool)
        self.stuck_q = np.zeros(ARM_N)
        self.limp = {"thumb": False, "index": False, "middle": False}
        self.closure = 0.0
        self.q_cmd = np.array(robot.home_arm, float)
        self.target = task["target"]
        self.dest = task["destination"]
        self.bin = np.array(robot.bin_xy[self.dest], float)
        self.thumb_pts = self._hand_points()
        self.gen = None
        self.obs = None
        self.q_ref = np.array([-0.1, -0.45, 0.0, 0.1, -1.1, 0.0, 0.0])
        self.bad_yaws = []
        self.za_prev = (0.0, -10.0)
        self.noise = 0.0
        self.cmd_rng = [np.full(ARM_N, 9.0), np.full(ARM_N, -9.0)]
        self.read_rng = [np.full(ARM_N, 9.0), np.full(ARM_N, -9.0)]
        self.hist = []
        self.steps = 0

    # ------------------------------------------------------------------ kinematics
    def _fk_data(self, q, hand_q=None):
        self.d.qpos[self.qadr] = q
        if hand_q is not None:
            self.d.qpos[np.array(self.r.hand_qpos_adr)] = hand_q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q):
        self._fk_data(q)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def _hand_points(self):
        out = []
        m = self.m
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if not (name.startswith("right_hand") or name.startswith("right_wrist")):
                continue
            if m.geom_contype[g] == 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            adr, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            out.append((g, np.array(m.mesh_vert[adr:adr + n], float)))
        return out

    def lowest_z(self, q, hand_q):
        self._fk_data(q, hand_q)
        z = 10.0
        for g, V in self.thumb_pts:
            R = self.d.geom_xmat[g].reshape(3, 3)
            z = min(z, float((V @ R[2]).min() + self.d.geom_xpos[g][2]))
        return z

    def bounds(self):
        lo = np.maximum(self.lo, self.lo - self.b) + 1e-4
        hi = np.minimum(self.hi, self.hi - self.b) - 1e-4
        lo = np.where(self.stuck, self.stuck_q, lo)
        hi = np.where(self.stuck, self.stuck_q, hi)
        return lo, hi

    def ik(self, p, R, q0, wrot=0.15, iters=60):
        lo, hi = self.bounds()
        q = np.clip(q0, lo, hi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        free = ~self.stuck
        for _ in range(iters):
            self._fk_data(q)
            Rc = self.d.site_xmat[self.sid].reshape(3, 3)
            e = np.r_[p - self.d.site_xpos[self.sid], wrot * log_rot(R @ Rc.T)]
            if np.linalg.norm(e) < 2e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dadr], wrot * jr[:, self.dadr]]) * free
            # pinned joints (at a limit and pushing outward) are removed
            act = np.ones(ARM_N, bool)
            for _k in range(3):
                Ja = J * act
                dq = Ja.T @ np.linalg.solve(Ja @ Ja.T + 2e-4 * np.eye(6), e)
                viol = ((q >= hi - 1e-6) & (dq > 0)) | ((q <= lo + 1e-6) & (dq < 0))
                if not np.any(viol & act):
                    break
                act &= ~viol
            Ja = J * act
            N = np.eye(ARM_N) - Ja.T @ np.linalg.solve(Ja @ Ja.T + 2e-4 * np.eye(6), Ja)
            dq = dq + 0.04 * (N @ ((self.q_ref - q) * free * act))
            q = np.clip(q + np.clip(dq, -0.25, 0.25), lo, hi)
        self._fk_data(q)
        Rc = self.d.site_xmat[self.sid].reshape(3, 3)
        ep = np.linalg.norm(p - self.d.site_xpos[self.sid])
        er = np.linalg.norm(log_rot(R @ Rc.T))
        return q, ep, er

    def penetration(self, q):
        """total overlap of the right arm with the robot body, table and bins."""
        m, d = self.m, self.d
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        tot = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            n1 = m.body(m.geom_bodyid[c.geom1]).name
            n2 = m.body(m.geom_bodyid[c.geom2]).name
            if n1.startswith("block") or n2.startswith("block"):
                continue
            a1, a2 = n1.startswith("right_"), n2.startswith("right_")
            if (a1 or a2) and not (n1.startswith("right_hand") and n2.startswith("right_hand")):
                tot += max(0.0, -c.dist)
        return tot

    def ik_best(self, p, R, wrot=0.15):
        seeds = [self.q_cmd, self.q_ref,
                 np.array([0.35, -0.35, -0.6, 0.0, -1.15, -0.8, -0.1]),
                 np.array([0.4, -0.5, 0.1, -0.35, -1.15, 0.05, -0.1]),
                 np.array([0.2, -0.2, 0.3, -0.3, -1.5, 0.2, 0.05]),
                 np.array([-0.7, -0.3, 0.3, 0.8, -1.1, 0.1, 0.0]),
                 np.array([-0.95, -0.7, 0.4, 1.4, -0.9, -0.6, -0.4])]
        best = None
        for s in seeds:
            q, ep, er = self.ik(p, R, s, wrot, iters=100)
            cost = (ep * 10 + er + 0.03 * np.linalg.norm(q - self.q_cmd)
                    + 0.03 * np.linalg.norm(q - self.q_ref)
                    + (10 * self.penetration(q) if ep < 0.05 else 10.0))
            if best is None or cost < best[0]:
                best = (cost, q, ep, er)
        return best[1], best[2], best[3]

    # ------------------------------------------------------------------ primitives
    def q_meas(self):
        return np.array(self.obs["qpos"][:ARM_N], float) - self.b

    def site_est(self):
        return self.fk(self.q_meas())

    def cube(self):
        if self.noise < 4e-4 or len(self.hist) < 2:
            return np.array(self.obs["blocks"][self.target]["pos"], float)
        return np.mean(self.hist[-4:], axis=0)

    def record(self):
        self.hist = self.hist[-11:] + [np.array(self.obs["blocks"][self.target]["pos"], float)]
        if self.steps <= 12:
            if self.steps == 12:
                # nothing has moved yet: the scatter of the readings is sensor noise
                self.noise = float(np.std(self.hist, axis=0).mean())
                if self.noise > 4e-4:
                    print("noisy cube readings", round(self.noise, 4))
            self.steps += 1

    def step(self, q=None, closure=None):
        if q is not None:
            self.q_cmd = np.array(q, float)
        if closure is not None:
            self.closure = float(closure)
        cmd = np.clip(self.q_cmd + self.b, self.lo, self.hi)
        self.obs = yield np.r_[cmd, self.closure]
        self.record()
        read = np.array(self.obs["qpos"][:ARM_N], float)
        self.cmd_rng = [np.minimum(self.cmd_rng[0], cmd), np.maximum(self.cmd_rng[1], cmd)]
        self.read_rng = [np.minimum(self.read_rng[0], read), np.maximum(self.read_rng[1], read)]

    def hold(self, n):
        for _ in range(n):
            yield from self.step()

    def settle(self, max_steps=40, tol=0.008):
        cmd = np.clip(self.q_cmd + self.b, self.lo, self.hi)
        still = 0
        for _ in range(max_steps):
            at = np.abs(np.array(self.obs["arm_target"]) - cmd).max() < 2e-3
            v = np.abs(np.array(self.obs["qvel"][:ARM_N])).max()
            still = still + 1 if (at and v < 0.06) else 0
            if still >= 2:
                break
            yield from self.step()

    def check_stuck(self, q_start):
        read = np.array(self.obs["qpos"][:ARM_N]) - self.b
        for j in range(ARM_N):
            want = self.q_cmd[j] - q_start[j]
            got = read[j] - q_start[j]
            if abs(want) > 0.09 and abs(got) < 0.015 and not self.stuck.any():
                self.stuck[j] = True
                self.stuck_q[j] = read[j]
                print("joint looks stuck:", j, "wanted", round(float(want), 2), "got", round(float(got), 3))

    def move_joint(self, q_goal, speed=1.4, closure=None, settle=True):
        q0 = self.q_cmd.copy()
        dist = np.abs(q_goal - q0).max()
        n = max(1, int(np.ceil(dist * 1.3 / (speed * self.dt))))
        for i in range(1, n + 1):
            s = i / n
            s = 0.5 * s + 0.5 * (3 * s * s - 2 * s ** 3)
            yield from self.step(q0 + s * (q_goal - q0), closure)
        if settle:
            yield from self.settle()

    def move_line(self, p_goal, R_goal, speed=0.15, settle=True, wrot=0.15, stop=None):
        p0, R0 = self.fk(self.q_cmd)
        w = log_rot(R_goal @ R0.T)
        dist = np.linalg.norm(p_goal - p0)
        n = max(1, int(np.ceil(max(dist / (speed * self.dt), np.linalg.norm(w) / (1.2 * self.dt)))))
        q = self.q_cmd.copy()
        for i in range(1, n + 1):
            s = i / n
            q_new, _, _ = self.ik(p0 + s * (p_goal - p0), exp_rot(s * w) @ R0, q, wrot, iters=30)
            q = q + np.clip(q_new - q, -0.078, 0.078)
            yield from self.step(q)
            if stop is not None and stop():
                return True
        if settle:
            yield from self.settle()
        return False

    # ------------------------------------------------------------------ calibration
    def pick_touch_spot(self):
        cubes = [np.array(v["pos"][:2]) for v in self.obs["blocks"].values()]
        bins = [np.array(v) for v in self.r.bin_xy.values()]
        tgt = self.cube()[:2]
        best = None
        # the thumb (lowest part) is ~5 cm behind the site and the table starts at x=0.14
        for x in np.arange(0.245, 0.306, 0.015):
            for y in np.arange(-0.36, -0.11, 0.02):
                p = np.array([x, y])
                # footprint of the hand around the site: thumb is ~5 cm behind, fingers ahead
                clear = min(min(np.linalg.norm(p + np.array([dx, 0]) - c) for dx in (-0.05, 0.0, 0.05))
                            for c in cubes)
                clear_bin = min(np.max(np.abs(p + np.array([0.04, 0]) - b)) for b in bins)
                score = min(clear, 0.11) + 0.5 * min(clear_bin - 0.09, 0.0) - 0.1 * np.linalg.norm(p - tgt)
                if best is None or score > best[0]:
                    best = (score, p)
        return best[1]

    def solve_offset(self, joint, q_reading, hand_q, z_true):
        """offset on one joint such that the hand's lowest point is at z_true."""
        x = 0.0
        for _ in range(8):
            q = q_reading.copy()
            q[joint] -= x
            f = self.lowest_z(q, hand_q) - z_true
            q[joint] -= 0.01
            g = (self.lowest_z(q, hand_q) - z_true - f) / 0.01
            if abs(g) < 0.05:
                return None
            x = float(np.clip(x - f / g, -0.3, 0.3))
        return x

    def calibrate(self):
        spot = self.pick_touch_spot()
        R = rot_top(0.1)
        high = np.array([spot[0], spot[1], 0.93])
        q_high, _, _ = self.ik_best(high, R)
        # finger test while moving: close fully, look at which fingers follow
        q0 = self.q_cmd.copy()
        dist = np.abs(q_high - q0).max()
        n = max(1, int(np.ceil(dist * 1.3 / (1.3 * self.dt))))
        tested = False
        full = 0
        i = 0
        while i < n or not tested:
            i += 1
            s = min(1.0, i / n)
            s = 0.5 * s + 0.5 * (3 * s * s - 2 * s ** 3)
            if not tested:
                self.closure = 1.0
                full = full + 1 if self.obs["closure"] > 0.99 else 0
                if full >= 8:
                    self.check_fingers()
                    tested = True
                    self.closure = 0.0
                if i > 60:
                    tested = True
                    self.closure = 0.0
            yield from self.step(q0 + s * (q_high - q0))
        self.closure = 0.0
        yield from self.settle()
        self.check_stuck(q0)
        if self.stuck.any():
            q_high, _, _ = self.ik_best(high, R)
            yield from self.move_joint(q_high)
        for _ in range(15):
            if self.obs["closure"] < 0.02:
                break
            yield from self.step()

        start = np.array([spot[0], spot[1], 0.875])
        yield from self.move_line(start, R, speed=0.15)
        hits = [0]

        def contact():
            at = np.array(self.obs["arm_target"]) - self.b
            za = self.fk(at)[0][2]
            zm = self.fk(self.q_meas())[0][2]
            hits[0] = hits[0] + 1 if zm - za > 0.0045 else 0
            return hits[0] >= 2

        got = yield from self.move_line(np.array([spot[0], spot[1], 0.745]), R, speed=0.05,
                                        settle=False, stop=contact)
        if not got:
            got = False
            for _ in range(15):
                yield from self.step()
                if contact():
                    got = True
                    break
        if got:
            q_read = np.array(self.obs["qpos"][:ARM_N], float)
            hand_q = np.array(self.obs["qpos"][ARM_N:], float)
            self.touch = (q_read, hand_q)
            off = self.solve_offset(0, q_read, hand_q, TABLE_Z)
            print("touch: site z", round(float(self.fk(q_read)[0][2]), 4), "pitch offset deg",
                  None if off is None else round(np.degrees(off), 2))
            if off is not None and np.radians(2.0) < abs(off) < np.radians(12.0) and not self.stuck.any():
                self.apply_offset(0, off)
        else:
            self.touch = None
            print("touch: no contact")
        # lift straight up from where we are
        p, _ = self.fk(self.q_meas())
        self.q_cmd = self.q_meas()
        yield from self.move_line(np.array([p[0], p[1], 0.91]), R, speed=0.2, settle=False)

    def apply_offset(self, joint, off):
        # keep the raw command continuous while changing the estimate
        raw = self.q_cmd + self.b
        self.b = np.zeros(ARM_N)
        self.b[joint] = off
        self.q_cmd = raw - self.b

    def check_fingers(self):
        h = np.array(self.obs["qpos"][ARM_N:], float)
        self.limp["thumb"] = bool(h[1] > -0.1 and h[2] > -0.1)
        self.limp["index"] = bool(abs(h[3]) < 0.35)
        self.limp["middle"] = bool(abs(h[5]) < 0.35)
        if any(self.limp.values()):
            print("limp fingers:", self.limp, np.round(h, 2))

    # ------------------------------------------------------------------ grasp / place
    def choose_yaw(self, cube_pos, cube_yaw, c, attempt):
        cands = []
        for k in range(-3, 4):
            psi = cube_yaw + k * np.pi / 2
            psi = (psi + np.pi) % (2 * np.pi) - np.pi
            if -0.85 < psi < 1.2:
                R = rot_top(psi)
                p = cube_pos - R @ c
                q1, e1, r1 = self.ik_best(p, R)
                q2, e2, r2 = self.ik(p + [0, 0, 0.08], R, q1, iters=120)
                cost = 10 * (e1 + e2) + (r1 + r2) + 0.08 * abs(psi - 0.2)
                cands.append((cost, psi, q1, q2))
        cands.sort(key=lambda t: t[0])
        return cands[0]

    def grasp(self, attempt, xy_off):
        cz = 0.0
        if self.limp["index"]:
            cz = -0.012
        elif self.limp["middle"]:
            cz = 0.012
        c = np.array([0.006, 0.008, cz])
        cube = self.cube()
        yaw = self.obs["blocks"][self.target]["yaw"]
        cube_fix = cube.copy()
        cube_fix[2] = max(min(cube[2], 0.83), 0.80)
        _, psi, _, _ = self.choose_yaw(cube_fix, yaw, c, attempt)
        R = rot_top(psi)
        p = cube_fix - R @ c
        p[:2] += xy_off
        pre = p + np.array([0, 0, 0.085])
        q_pre, _, _ = self.ik(pre, R, self.ik_best(p, R)[0], iters=150)
        # travel at a safe height first, then come down to the pre-grasp pose
        cur, _ = self.fk(self.q_cmd)
        if np.linalg.norm(cur[:2] - pre[:2]) > 0.05:
            yield from self.move_line(np.array([pre[0], pre[1], max(pre[2], 0.91)]), R, speed=0.3, settle=False)
        yield from self.move_joint(q_pre, speed=1.2, closure=0.0)
        yield from self.correct(pre, R)
        # the cube may have been nudged: update
        newc = self.cube()
        p[:2] += newc[:2] - cube[:2]
        yield from self.move_line(p, R, speed=0.10)
        yield from self.correct(p, R)
        # close
        for i in range(1, 16):
            yield from self.step(closure=i / 15)
        for _ in range(30):
            if self.obs["closure"] > 0.99:
                break
            yield from self.step()
        yield from self.hold(8)
        site, Rm = self.site_est()
        z0 = self.cube()[2]
        lift = self.fk(self.q_cmd)[0] + np.array([0, 0, 0.11])
        yield from self.move_line(lift, R, speed=0.15)
        ok = self.holding() and self.cube()[2] > z0 + 0.05
        print("grasp attempt", attempt, "ok" if ok else "FAILED", "psi", round(float(psi), 2),
              "cube", np.round(self.cube(), 3))
        return ok, R, psi

    def correct(self, p, R, iters=1):
        """remove servo error measured by the (calibrated) joint readings."""
        for _ in range(iters):
            site, _ = self.site_est()
            err = p - site
            if np.linalg.norm(err) < 0.006 or np.linalg.norm(err) > 0.06:
                return
            yield from self.move_line(self.fk(self.q_cmd)[0] + err, R, speed=0.05)

    def holding(self):
        site, _ = self.site_est()
        return self.cube()[2] > 0.845 and np.linalg.norm(self.cube() - site) < 0.09

    def place(self, R_g, psi):
        site, Rm = self.site_est()
        rel = Rm.T @ (self.cube() - site)
        travel_z = 0.915
        best = None
        for psi_c in [float(np.clip(psi, -0.3, 0.3)), 0.0, -0.4, 0.4, 0.8]:
            Rc = rot_top(psi_c)
            q1, e1, r1 = self.ik_best(np.array([self.bin[0], self.bin[1], 0.866]) - Rc @ rel, Rc)
            cost = 10 * e1 + r1 + 5 * self.penetration(q1) + 0.03 * abs(psi_c - psi)
            if best is None or cost < best[0]:
                best = (cost, Rc)
        R = best[1]

        def lost():
            return not self.holding()

        def goal_site(cube_goal):
            return cube_goal - R @ rel

        cg = np.array([self.bin[0], self.bin[1], travel_z])
        start = self.cube()
        # rise to travel height, then go across
        p_now = self.fk(self.q_cmd)[0]
        if start[2] < travel_z - 0.01:
            if (yield from self.move_line(p_now + [0, 0, travel_z - start[2]], R_g, speed=0.15, settle=False, stop=lost)):
                return False
        if (yield from self.transport(goal_site(cg), R, lost)):
            return False
        # closed loop on the cube itself
        for k, (z, tol) in enumerate([(travel_z, 0.02), (0.866, 0.012)]):
            cg = np.array([self.bin[0], self.bin[1], z])
            for it in range(3):
                if not self.holding():
                    return False
                err = cg - self.cube()
                if np.linalg.norm(err[:2]) < tol and abs(err[2]) < 0.012:
                    break
                p_cmd = self.fk(self.q_cmd)[0]
                if (yield from self.move_line(p_cmd + np.clip(err, -0.15, 0.15), R, speed=0.12, stop=lost)):
                    return False
            print("over bin step", k, "cube", np.round(self.cube(), 3), "err", np.round(cg - self.cube(), 3))
        # release
        for i in range(1, 9):
            yield from self.step(closure=1 - i / 8)
        for _ in range(30):
            if self.obs["closure"] < 0.02:
                break
            yield from self.step()
        yield from self.hold(10)
        p_cmd = self.fk(self.q_cmd)[0]
        yield from self.move_line(p_cmd + np.array([-0.02, 0, 0.07]), R, speed=0.12)
        return True

    def in_bin(self):
        c = self.cube()
        h = self.r.bin_inner_half_size
        return abs(c[0] - self.bin[0]) < h and abs(c[1] - self.bin[1]) < h and c[2] < TABLE_Z + 0.08

    def run(self):
        yield from self.calibrate()
        offs = [(0, 0), (0, 0), (-0.02, 0), (0.025, 0), (0, 0.025), (0, -0.025),
                (-0.03, 0.025), (-0.03, -0.025), (0.035, 0.025), (0.035, -0.025),
                (-0.045, 0), (0.045, 0), (0, 0.045), (0, -0.045)]
        attempt = 0
        while True:
            xy = np.array(offs[attempt % len(offs)], float)
            ok, R, psi = yield from self.grasp(attempt, xy)
            attempt += 1
            if ok:
                placed = yield from self.place(R, psi)
                if placed:
                    for _ in range(25):
                        yield from self.step()
                    if self.in_bin():
                        # keep clear and wait for the judge
                        p = self.fk(self.q_cmd)[0]
                        yield from self.move_line(p + np.array([-0.05, 0, 0.04]), R, speed=0.15)
                        while self.in_bin():
                            yield from self.step()
                print("cube lost or missed; cube at", np.round(self.cube(), 3))
                attempt = max(attempt - 1, 0)
            # open and back off upwards before retrying
            for i in range(10):
                yield from self.step(closure=max(0.0, self.closure - 0.15))
            p = self.fk(self.q_cmd)[0]
            p[2] = max(p[2], 0.92)
            yield from self.move_line(p, rot_top(0.1), speed=0.2)

    # ------------------------------------------------------------------ overrides
    def move_joint(self, q_goal, speed=1.4, closure=None, settle=True, stop=None):
        q0 = self.q_cmd.copy()
        dist = np.abs(q_goal - q0).max()
        n = max(1, int(np.ceil(dist * 1.3 / (speed * self.dt))))
        for i in range(1, n + 1):
            s = i / n
            s = 0.5 * s + 0.5 * (3 * s * s - 2 * s ** 3)
            yield from self.step(q0 + s * (q_goal - q0), closure)
            if stop is not None and stop():
                return True
        if settle:
            yield from self.settle()
        return False

    def transport(self, p_goal, R_goal, stop):
        """Cartesian line if the arm can follow it to the end, otherwise a joint-space move."""
        p0, R0 = self.fk(self.q_cmd)
        w = log_rot(R_goal @ R0.T)
        q = self.q_cmd.copy()
        for i in range(1, 13):
            s = i / 12
            q, ep, er = self.ik(p0 + s * (p_goal - p0), exp_rot(s * w) @ R0, q, 0.15, iters=40)
        if ep < 0.012 and er < 0.15 and self.penetration(q) < 0.03:
            return (yield from self.move_line(p_goal, R_goal, speed=0.22, stop=stop))
        q_goal, _, _ = self.ik_best(p_goal, R_goal)
        return (yield from self.move_joint(q_goal, speed=0.85, stop=stop))

    def choose_yaw(self, cube_pos, cube_yaw, c):
        cands = []
        for k in range(-3, 4):
            psi = cube_yaw + k * np.pi / 2
            psi = (psi + np.pi) % (2 * np.pi) - np.pi
            if -1.0 < psi < 1.5:
                R = rot_top(psi)
                p = cube_pos - R @ c
                q1, e1, r1 = self.ik_best(p, R)
                q2, e2, r2 = self.ik(p - 0.05 * R[:, 0] + [0, 0, 0.085], R, q1, iters=120)
                cost = (10 * (e1 + e2) + (r1 + r2) + 0.08 * abs(psi - 0.2)
                        + 5 * (self.penetration(q1) + self.penetration(q2)))
                tip = cube_pos[:2] + 0.085 * R[:2, 0]
                for bx in self.r.bin_xy.values():
                    over = 0.085 - np.max(np.abs(tip - np.array(bx)))
                    cost += 8 * max(0.0, over)
                cost += 0.3 * sum(abs(np.angle(np.exp(1j * (psi - b)))) < 0.2 for b in self.bad_yaws)
                others = [np.array(v["pos"][:2]) for k, v in self.obs["blocks"].items() if k != self.target]
                h = R[:2, 0]
                choice = None
                for bd, extra in ((0.05, 0.0), (0.025, 0.15), (0.008, 0.35)):
                    # thumb path (behind the cube) and closing fingers (in front) vs other cubes
                    pts = [cube_pos[:2] - (0.05 + bd) * h, cube_pos[:2] - 0.05 * h, cube_pos[:2] + 0.055 * h]
                    hit = sum(max(0.0, 0.058 - np.linalg.norm(t - o)) for t in pts for o in others)
                    tot = cost + extra + 25 * hit
                    if choice is None or tot < choice[0]:
                        choice = (tot, psi, q1, bd)
                cands.append(choice)
        cands.sort(key=lambda t: t[0])
        return cands[0]

    def arm_blocked(self, thresh=0.008):
        """the hand lags its command in height (beyond normal servo lag): it rests on something."""
        za = self.fk(np.array(self.obs["arm_target"]) - self.b)[0][2]
        zm = self.fk(self.q_meas())[0][2]
        prev, t = self.za_prev
        self.za_prev = (za, self.obs["t"])
        if self.obs["t"] - t > 1.5 * self.dt:
            return False
        lag = 0.05 * max(0.0, (prev - za) / self.dt)
        return zm - za > thresh + lag

    def grasp(self, attempt, off):
        """off = (extra along the fingers, extra lateral, extra height) in metres."""
        cz = 0.0
        if self.limp["index"]:
            cz = -0.012
        elif self.limp["middle"]:
            cz = 0.012
        c = np.array([0.006, 0.008, cz])
        # a joint that was commanded to move a fair amount but never did is stuck
        asked = self.cmd_rng[1] - self.cmd_rng[0]
        moved = self.read_rng[1] - self.read_rng[0]
        for j in range(ARM_N):
            if not self.stuck.any() and asked[j] > 0.2 and moved[j] < 0.02:
                self.stuck[j] = True
                self.stuck_q[j] = self.obs["qpos"][j] - self.b[j]
                print("joint looks stuck:", j)
        cube = self.cube()
        yaw = self.obs["blocks"][self.target]["yaw"]
        cube_fix = cube.copy()
        cube_fix[2] = max(min(cube[2], 0.83), 0.80)
        _, psi, q_at, bd = self.choose_yaw(cube_fix, yaw, c)
        R = rot_top(psi)
        fwd, lat = R[:, 0].copy(), R[:, 2].copy()
        p = cube_fix - R @ c + off[0] * fwd + off[1] * lat + np.array([0, 0, off[2]])
        # would the closing fingers reach over a bin wall?  then angle them upward
        tip = cube_fix[:2] + 0.09 * fwd[:2]
        if any(np.max(np.abs(tip - np.array(v))) < 0.074 for v in self.r.bin_xy.values()):
            R = rot_top(psi, -0.22)
            p = cube_fix - R @ c + off[0] * fwd + off[1] * lat + np.array([0, 0, off[2] + 0.009])
            q_at = self.ik_best(p, R)[0]
        back = p - bd * fwd
        pre = back + np.array([0, 0, 0.085])
        q_pre, _, _ = self.ik(pre, R, q_at, iters=150)
        # travel at a safe height first, then come down to the pre-grasp pose
        cur, _ = self.fk(self.q_cmd)
        if np.linalg.norm(cur[:2] - pre[:2]) > 0.05:
            yield from self.move_line(np.array([pre[0], pre[1], max(pre[2], 0.91)]), R, speed=0.3, settle=False)
        yield from self.move_joint(q_pre, speed=1.2, closure=0.0)
        yield from self.correct(pre, R)
        start = self.cube()
        shift = start - cube
        back[:2] += shift[:2]
        p[:2] += shift[:2]

        def bumped():
            moved = np.linalg.norm(self.cube() - start) > 0.008 + 2 * self.noise
            return moved or self.arm_blocked(0.008 + 2 * self.noise)

        if (yield from self.move_line(back, R, speed=0.12, stop=bumped)):
            print("bumped on the way down", np.round(self.cube() - start, 3))
            self.bad_yaws.append(psi)
            self.got_touch = True
            return False, R, psi
        yield from self.correct(back, R)
        # slide forward until the thumb meets the cube: this measures the true position
        start = self.cube()

        def touched():
            return np.linalg.norm(self.cube()[:2] - start[:2]) > max(0.003, 2.5 * self.noise)

        got = yield from self.move_line(p + 0.035 * fwd, R, speed=0.065, settle=False, stop=touched)
        if not got:
            for _ in range(14):
                yield from self.step()
                if touched():
                    got = True
                    break
        print("slide", "touched" if got else "no touch", "travel",
              round(float((self.fk(np.array(self.obs["arm_target"]) - self.b)[0] - back) @ fwd), 3))
        if not got and attempt < 3 and not self.limp["thumb"]:
            return False, R, psi
        yield from self.settle(max_steps=25)
        self.got_touch = got
        if got:
            # back off so the closing fingers reach less far forward (bin rims are close)
            yield from self.move_line(self.fk(self.q_cmd)[0] - 0.015 * fwd, R, speed=0.05)
        for i in range(1, 16):
            yield from self.step(closure=i / 15)
        for _ in range(30):
            if self.obs["closure"] > 0.99:
                break
            yield from self.step()
        yield from self.hold(7)
        z0 = self.cube()[2]
        lift = self.fk(self.q_cmd)[0] + np.array([0, 0, 0.11])
        yield from self.move_line(lift, R, speed=0.15)
        ok = self.holding() and self.cube()[2] > z0 + 0.05
        print("grasp attempt", attempt, "ok" if ok else "FAILED", "psi", round(float(psi), 2),
              "cube", np.round(self.cube(), 3))
        return ok, R, psi

    def run(self):
        yield from self.calibrate()
        # (along the fingers, lateral, height) corrections tried in turn after a miss
        hyps = self.rank_hypotheses()
        # (hypothesis rank, lateral, height) tried in turn after misses
        plan = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 0.035, 0), (0, -0.035, 0), (3, 0, 0), (4, 0, 0),
                (0, 0, -0.02), (1, 0.035, 0), (1, -0.035, 0), (0, 0.055, 0), (0, -0.055, 0),
                (0, 0.025, 0.02), (0, -0.025, 0.02)]
        attempt = 0
        step = 0
        repeated = False
        while True:
            h, dlat, dz = plan[step % len(plan)]
            self.use_hypothesis(hyps[h % len(hyps)])
            self.got_touch = False
            ok, R, psi = yield from self.grasp(attempt, (0, dlat, dz))
            attempt += 1
            if ok:
                pass
            elif self.got_touch and not repeated:
                repeated = True      # the cube was where expected: same guess once more
            else:
                repeated = False
                step += 1
            if ok:
                placed = yield from self.place(R, psi)
                if placed:
                    for _ in range(25):
                        yield from self.step()
                    if self.in_bin():
                        # keep clear and wait for the judge
                        p = self.fk(self.q_cmd)[0]
                        yield from self.move_line(p + np.array([-0.05, 0, 0.04]), R, speed=0.15)
                        while self.in_bin():
                            yield from self.step()
                print("cube lost or missed; cube at", np.round(self.cube(), 3))
                attempt = max(attempt - 1, 0)
            # open and back off upwards before retrying
            for i in range(10):
                yield from self.step(closure=max(0.0, self.closure - 0.15))
            p = self.fk(self.q_cmd)[0]
            p[2] = max(p[2] + 0.04, 0.92)
            yield from self.move_line(p, R, speed=0.25, settle=False)

    def rank_hypotheses(self):
        """which single 8-degree sensor error (if any) best explains the height of the table touch."""
        if self.stuck.any():
            return [(None, 0.0)]
        if self.touch is None:
            return [(None, 0.0), (0, np.radians(8)), (0, -np.radians(8))]
        q_read, hand_q = self.touch
        out = []
        for joint, prior in [(None, 0.0), (0, 1.5), (3, 4.0), (1, 4.0), (2, 4.5)]:
            for sign in ([0] if joint is None else [1, -1]):
                off = sign * np.radians(8)
                q = q_read.copy()
                if joint is not None:
                    q[joint] -= off
                res = self.lowest_z(q, hand_q) - TABLE_Z
                if joint == 0:
                    fit = self.solve_offset(0, q_read, hand_q, TABLE_Z)
                    if fit is not None and np.radians(6.5) < sign * fit < np.radians(9.5):
                        off, res = fit, 0.0
                out.append(((res / 0.007) ** 2 + prior, joint, off))
        out.sort(key=lambda t: t[0])
        print("hypotheses", [(j, int(round(np.degrees(o))), round(float(s), 1)) for s, j, o in out[:5]])
        return [(j, o) for _, j, o in out]

    def use_hypothesis(self, h):
        joint, off = h
        raw = self.q_cmd + self.b
        self.b = np.zeros(ARM_N)
        if joint is not None:
            self.b[joint] = off
        self.q_cmd = raw - self.b

    # ------------------------------------------------------------------
    def act(self, obs):
        if self.gen is None:
            self.obs = obs
            self.q_cmd = np.array(obs["arm_target"], float)
            self.gen = self.run()
            return next(self.gen)
        return self.gen.send(obs)
