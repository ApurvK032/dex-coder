import numpy as np
import mujoco

DOWN = np.array([0.0, 0.0, -1.0])
GX, GY = 0.007, -0.004   # grasp site relative to cube: along fingers / below cube centre
CLOSE = 0.77             # grip closure; squeezing further embeds the fingers in the cube
TOUCH_PSI = 0.3
ROLL_MAX = -0.2       # shoulder roll limit that keeps the arm clear of the torso
NULL_Q = np.array([0.4, -0.8, -0.3, 0.3, -0.5, 0.0, 0.0])
NULL_W = np.array([0.02, 0.2, 0.03, 0.02, 0.01, 0.01, 0.01])
OPEN_HAND = np.array([0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0])
EARLY_HAND = np.array([0.0, 0.25, 0.0, 0.4, 0.11, 0.4, 0.11])
HALF_HAND = np.array([0.0, 0.25, 0.0, 0.8, 0.22, 0.8, 0.22])
FINGERS = {"thumb": [1, 2], "index": [3, 4], "middle": [5, 6]}  # indices in hand joints


def rot_des(psi):
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    z = np.cross(x, DOWN)
    return np.column_stack([x, DOWN, z])


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site("grasp_site").id
        for i in range(self.m.ngeom):   # private model: keep 8 mm clear of the bins when planning
            if self.m.body(self.m.geom_bodyid[i]).name.startswith("bin_"):
                self.m.geom_margin[i] = 0.008
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.adr = np.array(robot.arm_qpos_adr)
        self.dof = np.array(robot.arm_dof_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.home = np.array(robot.home_arm)
        self.dt = robot.control_dt
        self.kp = np.array([self.m.actuator(n).gainprm[0] for n in robot.arm_joints])
        self.kd = np.array([-self.m.actuator(n).biasprm[2] for n in robot.arm_joints])
        self.offset = np.zeros(7)      # sensor reading - true angle
        self.integ = np.zeros(7)
        self.stuck = {}                # joint index -> value (sensor space)
        self.psi = 0.0
        self.failed_psi = []
        self.bad_count = np.zeros(7)
        self.q_des = self.home.copy()  # desired true joint angles
        self.cmd = self.home.copy()
        self.closure = 0.0
        self.finger_range = {k: 0.0 for k in FINGERS}
        self.hand0 = None
        self.obs = None
        self.gen = None
        self.log_t = 0.0
        # hand mesh vertices for table-contact geometry
        self.hand_geoms = []
        for i in range(self.m.ngeom):
            name = self.m.body(self.m.geom_bodyid[i]).name
            if (name.startswith("right_hand") or name.startswith("right_wrist_yaw")) and self.m.geom_contype[i]:
                did = self.m.geom_dataid[i]
                if self.m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and did >= 0:
                    a, n = self.m.mesh_vertadr[did], self.m.mesh_vertnum[did]
                    self.hand_geoms.append((i, np.array(self.m.mesh_vert[a:a + n], dtype=float)))

    # ------------------------------------------------------------------ kinematics
    def fk(self, q_true, hand=None):
        self.d.qpos[:] = self.obs["kin"].qpos
        self.d.qpos[self.adr] = q_true
        if hand is not None:
            self.d.qpos[self.hadr] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def lowest_point(self, q_true, hand):
        self.fk(q_true, hand)
        best = 1e9
        bp = None
        for i, v in self.hand_geoms:
            R = self.d.geom_xmat[i].reshape(3, 3)
            z = v @ R[2] + self.d.geom_xpos[i][2]
            k = int(np.argmin(z))
            if z[k] < best:
                best = z[k]
                bp = self.d.geom_xpos[i] + R @ v[k]
        return best, bp

    def ik(self, pos, R, q0, iters=25, w_rot=0.3):
        q = q0.copy()
        lo = self.lo - self.offset
        hi = self.hi - self.offset
        hi[1] = min(hi[1], ROLL_MAX)
        free = np.ones(7, bool)
        for j, v in self.stuck.items():
            q[j] = v - self.offset[j]
            free[j] = False
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        err = 0.0
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            e = np.concatenate([ep, w_rot * er])
            err = np.linalg.norm(e)
            if err < 5e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dof], w_rot * jr[:, self.dof]])
            J[:, ~free] = 0.0
            JJ = J @ J.T + 1e-4 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJ, e)
            null = np.eye(7) - J.T @ np.linalg.solve(JJ, J)
            dq += null @ (NULL_W * (NULL_Q - q))
            dq[~free] = 0.0
            n = np.max(np.abs(dq))
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, lo, hi)
        return q, err

    def q_meas(self):
        return np.array(self.obs["qpos"][:7]) - self.offset

    def site_now(self):
        return self.fk(self.q_meas())

    # ------------------------------------------------------------------ stepping
    def output(self):
        cmd = self.q_des + self.offset + self.integ
        for j, v in self.stuck.items():
            cmd[j] = v
        cmd = np.clip(cmd, self.lo, self.hi)
        cmd = np.clip(cmd, self.cmd - 0.08, self.cmd + 0.08)
        self.cmd = cmd
        return np.concatenate([cmd, [self.closure]])

    def step(self):
        """Send current targets, receive next observation."""
        self.obs = yield self.output()
        hq = np.array(self.obs["qpos"][7:])
        for k, idx in FINGERS.items():
            self.finger_range[k] = max(self.finger_range[k], float(np.sum(np.abs(hq[idx] - self.hand0[idx]))))

    def wait(self, n):
        for _ in range(n):
            yield from self.step()

    def settle(self, max_s=1.6, tol=0.012, integrate=True):
        """Wait until the arm has arrived at the commanded targets."""
        calm = 0
        for i in range(int(max_s / self.dt)):
            yield from self.step()
            q = np.array(self.obs["qpos"][:7])
            v = np.array(self.obs["qvel"][:7])
            want = self.q_des + self.offset
            for j, val in self.stuck.items():
                want[j] = val
            e = want - q
            sent = np.array(self.obs["arm_target"])
            arrived = np.max(np.abs(sent - (want + self.integ))) < 0.01  # commands took effect
            if np.max(np.abs(e)) < tol and np.max(np.abs(v)) < 0.08:
                calm += 1
                if calm >= 3:
                    return True
            else:
                calm = 0
            if integrate and arrived and np.max(np.abs(v)) < 0.3:
                self.integ = np.clip(self.integ + 0.06 * np.where(np.abs(e) < 0.25, e, 0.0), -0.25, 0.25)
                # joint that does not respond at all
                self.bad_count = np.where(np.abs(e) > 0.12, self.bad_count + 1, 0)
                for j in range(7):
                    if self.bad_count[j] > 20 and j not in self.stuck:
                        print("joint does not follow", j, e[j])
                        self.stuck[j] = q[j]
        return False

    def move(self, pos, psi, speed=0.25, settle=True, max_s=1.6, tol=0.012, stop_if=None):
        """Straight-line Cartesian move of the grasp site."""
        p0, R0 = self.fk(self.q_des)
        psi0 = np.arctan2(R0[1, 0], R0[0, 0])
        dpsi = (psi - psi0 + np.pi) % (2 * np.pi) - np.pi
        dist = np.linalg.norm(pos - p0)
        n = max(1, int(np.ceil(max(dist / speed, abs(dpsi) / 2.0) / self.dt)))
        tilt0 = R0[:, 1]
        for i in range(1, n + 1):
            a = i / n
            R = rot_des(psi0 + a * dpsi)
            q, _ = self.ik(p0 + a * (pos - p0), R, self.q_des, iters=12)
            # respect the joint speed limit
            d = q - self.q_des
            sc = np.max(np.abs(d)) / 0.075
            if sc > 1:
                for k in range(int(np.ceil(sc))):
                    self.q_des = self.q_des + d / np.ceil(sc)
                    yield from self.step()
            else:
                self.q_des = q
                yield from self.step()
            if stop_if is not None and stop_if():
                return False
        q, _ = self.ik(pos, rot_des(psi), self.q_des, iters=60)
        self.q_des = q
        if settle:
            yield from self.settle(max_s=max_s, tol=tol)
        return True

    # ------------------------------------------------------------------ helpers
    def cube(self):
        return np.array(self.obs["blocks"][self.task["target"]]["pos"])

    def cube_yaw(self):
        return self.obs["blocks"][self.task["target"]]["yaw"]

    def z_shift(self):
        """Where the cube should sit along the hand z axis (index side positive)."""
        fr = self.finger_range
        if fr["index"] < 0.4 and fr["middle"] > 0.8:
            return -0.013
        if fr["middle"] < 0.4 and fr["index"] > 0.8:
            return 0.013
        return 0.0

    def choose_psi(self, pos):
        yaw = self.cube_yaw()
        others = [np.array(b["pos"])[:2] for k, b in self.obs["blocks"].items() if k != self.task["target"]]
        best = None
        for k, jitter in ((k, j) for k in range(-4, 5) for j in (0.0, -0.18, 0.18, -0.3, 0.3)):
            psi = yaw + k * np.pi / 2
            psi = (psi + np.pi) % (2 * np.pi) - np.pi + jitter
            if abs(psi) > np.radians(95):
                continue
            x = np.array([np.cos(psi), np.sin(psi)])
            # neighbouring cubes near the thumb or finger side
            crowd = 0.0
            for o in others:
                for off in (-0.06, -0.035, 0.035, 0.06):
                    d = np.linalg.norm(pos[:2] + off * x - o)
                    crowd += max(0.0, 0.055 - d)
            R = rot_des(psi)
            q = self.home - self.offset
            cost = 15 * crowd + 0.4 * abs(psi - 0.5) + 1.5 * abs(jitter)
            cost += sum(1.2 for f in self.failed_psi if abs(psi - f) < 0.12)   # try something else
            # reachability and clearance above the cube, at the grasp, while closing and at the lift
            for dz, hand in ((0.10, OPEN_HAND), (-GY, OPEN_HAND), (-GY, EARLY_HAND), (-GY, HALF_HAND),
                             (0.13, HALF_HAND)):
                p = pos + [0, 0, dz]
                q, e = self.ik(p, R, q, iters=60)
                cost += 30 * e + 2.0 * self.collisions(q, hand)
            if best is None or cost < best[0]:
                best = (cost, psi)
        return best[1]

    def collisions(self, q, hand):
        """Number of kinds of unwanted contact of the right arm at this pose."""
        self.fk(q, hand)
        mujoco.mj_collision(self.m, self.d)
        found = set()
        target = "block_" + self.task["target"]
        for c in self.d.contact[:self.d.ncon]:
            names = [self.m.body(self.m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)]
            arm = [n for n in names if n.startswith("right_") and "hip" not in n and "knee" not in n and "ankle" not in n]
            if len(arm) != 1:
                continue
            other = names[0] if names[1] == arm[0] else names[1]
            if other in (target, "table"):
                continue
            found.add((arm[0], other))
        return len(found)

    def contact_force(self):
        q = np.array(self.obs["qpos"][:7])
        v = np.array(self.obs["qvel"][:7])
        return self.kp * (np.array(self.obs["arm_target"]) - q) - self.kd * v

    # ------------------------------------------------------------------ calibration
    def touch_spot(self):
        cubes = [np.array(b["pos"])[:2] for b in self.obs["blocks"].values()]
        bins = [np.array(self.r.bin_xy[k]) for k in ("left", "right")]
        tgt = self.cube()[:2]
        best = None
        for x in (0.21, 0.24, 0.27, 0.30):
            for y in (-0.44, -0.40, -0.36, -0.32, -0.28, -0.24, -0.20, -0.16, -0.12, -0.08, -0.04, 0.0):
                pts = [np.array([x + dx, y]) for dx in (-0.07, -0.04, 0.0, 0.05)]
                clear = min(np.linalg.norm(p - c) for p in pts for c in cubes)
                # bins reach higher than the table
                bclear = min(max(abs(p[0] - b[0]), abs(p[1] - b[1])) for p in pts for b in bins) - 0.06
                score = min(clear - 0.04, bclear, 0.08) - 0.05 * np.linalg.norm(np.array([x, y]) - tgt)
                if best is None or score > best[0]:
                    q = self.home - self.offset
                    ok = True
                    for z in (0.93, 0.84, 0.75):
                        q, e = self.ik(np.array([x, y, z]), rot_des(TOUCH_PSI), q, iters=60)
                        ok = ok and e < 0.004
                        if z > 0.8:
                            ok = ok and self.collisions(q, OPEN_HAND) == 0
                    if ok:
                        best = (score, x, y)
        return best[1], best[2]

    def solve_delta(self, q, hand):
        """Shoulder-pitch error that puts the lowest hand point on the surface it touched."""
        def solve(height):
            delta, p = 0.0, None
            for _ in range(6):
                dq = np.zeros(7)
                dq[0] = delta
                z0, p = self.lowest_point(q - dq, hand)
                dq[0] = delta + 0.01
                z1, _p = self.lowest_point(q - dq, hand)
                g = (z1 - z0) / 0.01
                if abs(g) < 0.05:
                    return 1.0, p
                delta = float(np.clip(delta - (z0 - height) / g, -0.4, 0.4))
            return delta, p

        # did we land on top of a cube instead of the table?
        top, p = solve(self.r.table_height + 2 * self.r.block_half_size - 0.0005)
        for b in self.obs["blocks"].values():
            if abs(top) < np.radians(12) and np.linalg.norm(np.array(b["pos"])[:2] - p[:2]) < 0.04:
                return top
        return solve(self.r.table_height - 0.0005)[0]

    def calibrate(self):
        x, y = self.touch_spot()
        psi = TOUCH_PSI
        # finger self-test while moving to the touch spot
        self.closure = 1.0
        yield from self.move(np.array([x, y, 0.93]), psi, speed=0.3, max_s=1.2, tol=0.02)
        self.closure = 0.0
        yield from self.wait(14)
        yield from self.settle(max_s=0.6, tol=0.015)
        print("finger test", {k: round(v, 2) for k, v in self.finger_range.items()})
        hist = []
        hit = [None]

        def touched():
            q = self.q_meas()
            p, _ = self.fk(q)
            jp = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jp, None, self.sid)
            jz = jp[2, self.dof]
            f = float(jz @ self.contact_force()) / float(jz @ jz)
            hist.append((f, q.copy(), np.array(self.obs["qpos"][7:]), p[2]))
            if len(hist) < 18:
                return False
            base = np.array([h[0] for h in hist[-18:-3]])
            noise = np.median(np.abs(np.diff(base)))          # sensor noise level
            df = 0.5 * (f + hist[-2][0]) - np.median(base)
            if df < -max(4.0, 4.0 * noise):
                # accept only a contact that fits a plausible sensor error
                delta = self.solve_delta(q, np.array(self.obs["qpos"][7:]))
                if abs(delta) < np.radians(12.0):
                    hit[0] = delta
                    return True
            return False

        yield from self.move(np.array([x, y, 0.88]), psi, speed=0.2, max_s=0.8, tol=0.015)
        yield from self.move(np.array([x, y, 0.74]), psi, speed=0.045, settle=False, stop_if=touched)
        self.integ[:] = 0
        if hit[0] is not None:
            delta = hit[0]
            print(f"contact at t={self.obs['t']:.2f}, shoulder error estimate {np.degrees(delta):.2f} deg")
            if abs(delta) > 0.02:
                # current true angles change, commanded targets stay
                self.q_des[0] -= delta
                self.offset[0] = delta
        else:
            print("no contact found")
        # lift again
        p, _ = self.fk(self.q_des)
        self.cmd = np.array(self.obs["arm_target"])
        yield from self.move(np.array([p[0], p[1], 0.93]), psi, speed=0.2, settle=False)

    # ------------------------------------------------------------------ main script
    def script(self):
        yield from self.calibrate()
        retry = [(0, 0, 0), (0, 0, 0), (0.018, 0, 0), (-0.018, 0, 0), (0, 0.018, 0), (0, -0.018, 0),
                 (0, 0, -0.012), (0, 0, 0.012), (0.03, 0, 0), (-0.03, 0, 0), (0, 0.03, 0), (0, -0.03, 0)]
        attempt = 0
        while True:
            c = self.cube()
            if c[2] < self.r.table_height - 0.05:
                yield from self.wait(1000)
            if self.in_goal():
                self.closure = 0.0
                yield from self.wait(1000)
            off = np.array(retry[attempt % len(retry)], float)
            attempt += 1
            ok = yield from self.grasp(off)
            if not ok:
                self.failed_psi.append(self.psi)
                continue
            ok = yield from self.place()
            if ok:
                yield from self.wait(60)

    def in_goal(self):
        c = self.cube()
        b = self.r.bin_xy[self.task["destination"]]
        return (abs(c[0] - b[0]) < self.r.bin_inner_half_size and abs(c[1] - b[1]) < self.r.bin_inner_half_size
                and c[2] < self.r.table_height + self.r.bin_wall_height)

    def grasp(self, off):
        self.closure = 0.0
        c = self.cube()
        psi = self.psi = self.choose_psi(c)
        R = rot_des(psi)
        shift = self.z_shift()
        rel = R @ np.array([GX, GY, -shift]) + off
        print(f"grasp t={self.obs['t']:.2f} cube={np.round(c, 3)} psi={np.degrees(psi):.0f} shift={shift} off={off}")
        p, _ = self.fk(self.q_des)
        if p[2] < 0.90:
            yield from self.move(np.array([p[0], p[1], 0.93]), psi, speed=0.25, settle=False)
        yield from self.move(c + rel + [0, 0, 0.10], psi, speed=0.35, max_s=0.8, tol=0.025)
        c = self.cube()
        rel = R @ np.array([GX, GY, -shift]) + off
        yield from self.move(c + rel, psi, speed=0.15, max_s=1.4, tol=0.01)
        c2 = self.cube()
        if np.linalg.norm(c2[:2] - c[:2]) > 0.02:
            print("cube moved during approach", np.round(c2, 3))
            yield from self.move(c2 + rel + [0, 0, 0.10], psi, speed=0.2, settle=False)
            return False
        # close
        for i in range(20):
            self.closure = CLOSE * (i + 1) / 20
            yield from self.step()
        calm = 0
        for i in range(30):
            yield from self.step()
            hv = np.max(np.abs(np.array(self.obs["qvel"][7:])))
            calm = calm + 1 if hv < 0.15 else 0
            if self.obs["closure"] > CLOSE - 0.01 and calm >= 3 and i >= 4:
                break
        # lift
        z0 = self.cube()[2]
        p, _ = self.fk(self.q_des)

        def lost():
            s, _ = self.site_now()
            return s[2] - p[2] > 0.06 and self.cube()[2] - z0 < 0.02

        yield from self.move(np.array([p[0], p[1], 0.935]), psi, speed=0.2, max_s=0.8, tol=0.02, stop_if=lost)
        c = self.cube()
        s, _ = self.site_now()
        print(f"lift t={self.obs['t']:.2f} cube={np.round(c, 3)} site={np.round(s, 3)}")
        if c[2] - z0 < 0.05 or np.linalg.norm(c - s) > 0.09:
            self.closure = 0.0
            yield from self.wait(8)
            return False
        self.psi = psi
        return True

    def set_closure(self, value, n):
        start = self.closure
        for i in range(n):
            self.closure = start + (value - start) * (i + 1) / n
            yield from self.step()
        for i in range(30):
            yield from self.step()
            if (abs(self.obs["closure"] - value) < 0.01
                    and np.max(np.abs(np.array(self.obs["qvel"][7:]))) < 0.2 and i > 2):
                break

    def site_goal(self, cube_goal, psi):
        s, Rm = self.site_now()
        local = Rm.T @ (self.cube() - s)
        return cube_goal - rot_des(psi) @ local

    def place(self):
        b = np.array(self.r.bin_xy[self.task["destination"]], float)
        high = np.array([b[0], b[1], 0.93])
        costs = []
        for psi in (self.psi, -0.4, -0.1, 0.2, 0.5, 0.8):
            q = self.q_des
            cost = 0.15 * abs(psi - self.psi)
            for z, hand in ((0.93, HALF_HAND), (0.82, HALF_HAND), (0.82, OPEN_HAND), (0.95, OPEN_HAND)):
                q, e = self.ik(np.array([b[0], b[1], z]), rot_des(psi), q, iters=60)
                cost += 30 * e + 1.0 * self.collisions(q, hand)
            costs.append((cost, len(costs), psi))
        psi = min(costs)[2]

        def dropped():
            return self.cube()[2] < self.r.table_height + 0.06 and np.linalg.norm(self.cube()[:2] - b) > 0.07

        yield from self.move(self.site_goal(high, psi), psi, speed=0.3, max_s=0.8, tol=0.02, stop_if=dropped)
        if dropped():
            print("dropped during transport")
            return False
        low = np.array([b[0], b[1], 0.813])
        yield from self.move(self.site_goal(np.array([b[0], b[1], 0.91]), psi), psi, speed=0.15, max_s=0.8, tol=0.012, stop_if=dropped)
        yield from self.move(self.site_goal(low, psi), psi, speed=0.15, max_s=1.0, tol=0.01, stop_if=dropped)
        if dropped():
            print("dropped during transport")
            return False
        c = self.cube()
        if np.max(np.abs(c[:2] - b)) > 0.015 or c[2] > 0.825:
            print("correcting", np.round(c, 3))
            goal = self.site_goal(low, psi)
            yield from self.move(goal, psi, speed=0.08, max_s=1.2, tol=0.008)
        c = self.cube()
        print(f"release t={self.obs['t']:.2f} cube={np.round(c, 3)}")
        # open quickly in place (a slow opening tends to drag the cube along), then lift
        yield from self.set_closure(0.0, 3)
        p, _ = self.fk(self.q_des)
        yield from self.move(np.array([p[0], p[1], 0.95]), psi, speed=0.2, settle=False)
        yield from self.wait(25)
        return self.in_goal()

    # ------------------------------------------------------------------ interface
    def act(self, obs):
        if self.gen is None:
            self.obs = obs
            self.hand0 = np.array(obs["qpos"][7:])
            self.cmd = np.array(obs["arm_target"])
            self.q_des = np.array(obs["arm_target"])
            self.gen = self.script()
            return next(self.gen)
        return self.gen.send(obs)
