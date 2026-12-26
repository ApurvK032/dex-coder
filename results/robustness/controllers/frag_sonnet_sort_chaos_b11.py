"""Pick-and-place controller for the G1 right arm with Dex3 hand.

Robust to: wrong shoulder sensor (table-touch calibration), limp finger (detected and the
grasp shifted), late commands (all phase changes are driven by observed state), and grasp or
placement failures (verified from the cube pose and retried).
"""
import numpy as np
import mujoco

DEG = np.pi / 180.0
OFFSET_8 = 8.0 * DEG
# finger joint targets at closure 0.25, used to detect limp fingers (hand qpos order:
# thumb0..2, index0..1, middle0..1)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot_down(psi, beta=0.0):
    """Palm-down hand orientation, fingers pointing along heading psi, raised by beta."""
    c, s = np.cos(beta), np.sin(beta)
    x = np.array([np.cos(psi) * c, np.sin(psi) * c, s])
    y = np.array([np.cos(psi) * s, np.sin(psi) * s, -c])
    return np.column_stack([x, y, np.cross(x, y)])


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.jp = np.zeros((3, self.m.nv))
        self.jr = np.zeros((3, self.m.nv))
        self.dt = robot.control_dt
        self.target = task["target"]
        self.dest = task["destination"]
        self.table = robot.table_height
        self.half = robot.block_half_size

        # hand collision points (for the table probe)
        self.hand_geoms = []
        for g in range(self.m.ngeom):
            bname = self.m.body(self.m.geom_bodyid[g]).name
            if ("right_hand" in bname or bname == "right_wrist_yaw_link") and (
                    self.m.geom_contype[g] or self.m.geom_conaffinity[g]):
                if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = self.m.geom_dataid[g]
                    a, n = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
                    V = np.array(self.m.mesh_vert[a:a + n], dtype=float)
                else:
                    s = self.m.geom_size[g]
                    V = np.array([[i * s[0], j * s[1], k * s[2]]
                                  for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
                self.hand_geoms.append((g, V))

        self.delta = 0.0          # shoulder pitch sensor error (measured - true)
        self.bias = np.zeros(7)   # servo steady-state error compensation
        self.bias_on = False
        self.q_des = None
        self.p_cmd = None
        self.psi_cmd = None
        self.beta_cmd = 0.0
        self.closure = 0.0
        self.obs = None
        self.filtered = {}
        self.delay = 0.0
        self.z_shift = 0.0        # grasp offset along the site z axis (limp finger)
        self.gen = None
        self.last_action = None

    # ------------------------------------------------------------------ kinematics
    def _set(self, q, hand=None):
        d = self.d
        d.qpos[:] = self.obs["kin"].qpos
        d.qpos[self.r.arm_qpos_adr] = q
        if hand is not None:
            d.qpos[self.r.hand_qpos_adr] = hand
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)

    def fk(self, q):
        self._set(q)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, psi, q0, iters=8, beta=0.0, rest=None):
        rest = q0 if rest is None else rest
        R = rot_down(psi, beta)
        q = q0.copy()
        lo, hi = self.r.arm_lower + 0.01, self.r.arm_upper - 0.01
        d = self.d
        d.qpos[:] = self.obs["kin"].qpos
        for _ in range(iters):
            d.qpos[self.r.arm_qpos_adr] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            M = d.site_xmat[self.sid].reshape(3, 3)
            ep = p - d.site_xpos[self.sid]
            er = 0.5 * (np.cross(M[:, 0], R[:, 0]) + np.cross(M[:, 1], R[:, 1])
                        + np.cross(M[:, 2], R[:, 2]))
            mujoco.mj_jacSite(self.m, d, self.jp, self.jr, self.sid)
            J = np.vstack([self.jp[:, self.r.arm_dof_adr], 0.3 * self.jr[:, self.r.arm_dof_adr]])
            e = np.concatenate([ep, 0.3 * er])
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.05 * (rest - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        return q

    def solve(self, p, psi, beta=0.0):
        """IK from a few comfortable postures; avoids solutions that hit the robot itself."""
        best = None
        seeds = [(0.2, -0.3, 0.2, 0.3, 0.0, 0.0, 0.0), (0.0, -0.8, 0.0, 0.8, 0.0, 0.0, 0.0),
                 (-0.6, -0.5, 0.4, 1.2, -0.9, -0.3, -0.3), tuple(self.r.home_arm)]
        if self.q_des is not None:
            seeds.append(tuple(self.q_des))
        R = rot_down(psi, beta)
        for q0 in seeds:
            q0 = np.array(q0, dtype=float)
            q = self.ik(p, psi, q0, iters=60, beta=beta, rest=q0)
            pos, M = self.fk(q)
            er = 0.5 * sum(np.cross(M[:, i], R[:, i]) for i in range(3))
            e = np.linalg.norm(pos - p) + 0.1 * np.linalg.norm(er)
            if self.self_collision(q):
                e += 0.05
            if best is None or e < best[1]:
                best = (q, e)
            if e < 0.004:
                break
        return best

    def self_collision(self, q):
        self._set(q, self.obs["qpos"][7:14])
        mujoco.mj_forward(self.m, self.d)
        for i in range(self.d.ncon):
            con = self.d.contact[i]
            names = [self.m.body(self.m.geom_bodyid[g]).name for g in (con.geom1, con.geom2)]
            if any(n.startswith("right_") for n in names) and not any(
                    n.startswith(("block", "bin", "table", "world")) for n in names):
                return True
        return False

    def ik_error(self, p, psi, beta=0.0):
        return self.solve(p, psi, beta)[1]

    def q_true(self):
        q = np.array(self.obs["qpos"][:7], dtype=float)
        q[0] -= self.delta
        return q

    def site_now(self):
        return self.fk(self.q_true())

    def lowest_hand_z(self, q):
        self._set(q, self.obs["qpos"][7:14])
        mujoco.mj_forward(self.m, self.d)
        z = 1e9
        for g, V in self.hand_geoms:
            W = V @ self.d.geom_xmat[g].reshape(3, 3)[2] + self.d.geom_xpos[g][2]
            z = min(z, float(W.min()))
        return z

    def block(self, c=None):
        return np.array(self.obs["blocks"][c or self.target]["pos"], dtype=float)

    # ------------------------------------------------------------------ primitives
    def action(self):
        cmd = self.q_des.copy()
        cmd[0] += self.delta
        cmd += self.bias
        return np.append(cmd, self.closure)

    def step(self):
        """Send the current command and wait for the next observation."""
        if self.bias_on:
            o = self.obs
            if np.max(np.abs(o["qvel"][:7])) < 0.05:
                err = np.asarray(o["arm_target"]) - np.asarray(o["qpos"][:7])
                self.bias += 0.08 * (np.clip(err, -0.08, 0.08) - self.bias)
        yield self.action()

    def wait(self, seconds):
        for _ in range(int(round(seconds / self.dt))):
            yield from self.step()

    def travel(self, p, psi, speed=1.4, tol=0.012, settle=0.5, beta=0.0):
        """Joint-space move to a distant pose (smooth, no configuration jumps)."""
        goal = self.solve(p, psi, beta)[0]
        q0 = self.q_des.copy()
        p0, psi0, beta0 = self.p_cmd.copy(), self.psi_cmd, self.beta_cmd
        dpsi = wrap(psi - psi0)
        T = max(np.max(np.abs(goal - q0)) / speed, np.linalg.norm(p - p0) / 0.45, 0.2)
        n = int(np.ceil(T / self.dt * 1.2))
        for i in range(1, n + 1):
            s = i / n
            s = s * 0.6 + 0.4 * s * s * (3 - 2 * s)
            # Cartesian straight line, posture guided by the joint-space interpolation
            rest = q0 + s * (goal - q0)
            self.p_cmd = p0 + s * (p - p0)
            self.psi_cmd = psi0 + s * dpsi
            self.beta_cmd = beta0 + s * (beta - beta0)
            q = self.ik(self.p_cmd, self.psi_cmd, self.q_des, iters=5, beta=self.beta_cmd, rest=rest)
            self.q_des = self.q_des + np.clip(q - self.q_des, -0.075, 0.075)
            yield from self.step()
        self.psi_cmd = psi
        q = self.ik(p, psi, self.q_des, iters=25, beta=beta, rest=goal)
        if np.linalg.norm(self.fk(q)[0] - p) > 0.006 or self.self_collision(q):
            q = goal
        for _ in range(60):
            self.q_des = self.q_des + np.clip(q - self.q_des, -0.07, 0.07)
            yield from self.step()
            if np.max(np.abs(q - self.q_des)) < 0.005:
                break
        yield from self.arrive(tol, settle)

    def arrive(self, tol, settle):
        goal_pos = self.fk(self.q_des)[0]
        t_end = self.obs["t"] + settle + self.delay
        while self.obs["t"] < t_end:
            pos = self.site_now()[0]
            if np.linalg.norm(pos - goal_pos) < tol and np.max(np.abs(self.obs["qvel"][:7])) < 0.25:
                break
            yield from self.step()

    def move(self, p, psi, speed=0.25, tol=0.008, settle=0.8, turn=2.0, beta=0.0):
        """Straight-line Cartesian move (for short, precise motions)."""
        p0, psi0, beta0 = self.p_cmd.copy(), self.psi_cmd, self.beta_cmd
        dpsi = wrap(psi - psi0)
        dist = np.linalg.norm(p - p0)
        T = max(dist / speed, abs(dpsi) / turn, abs(beta - beta0) / turn, self.dt)
        n = int(np.ceil(T / self.dt * 1.15))
        for i in range(1, n + 1):
            s = i / n
            # trapezoid-like smooth profile
            s = s * 0.7 + 0.3 * s * s * (3 - 2 * s)
            self.p_cmd = p0 + s * (p - p0)
            self.psi_cmd = psi0 + s * dpsi
            self.beta_cmd = beta0 + s * (beta - beta0)
            self.q_des = self.ik(self.p_cmd, self.psi_cmd, self.q_des, beta=self.beta_cmd)
            yield from self.step()
        self.psi_cmd = psi
        self.q_des = self.ik(p, psi, self.q_des, iters=20, beta=beta)
        yield from self.arrive(tol, settle)

    def set_closure(self, c, rate=1.5, settle=0.2):
        c0 = self.closure
        n = max(1, int(np.ceil(abs(c - c0) / rate / self.dt)))
        for i in range(1, n + 1):
            self.closure = c0 + (c - c0) * i / n
            yield from self.step()
        t_end = self.obs["t"] + 1.0
        while self.obs["t"] < t_end and abs(self.obs["closure"] - c) > 0.01:
            yield from self.step()
        yield from self.wait(settle)

    # ------------------------------------------------------------------ phases
    def startup(self):
        """Raise to the probe point, measuring command latency on the way."""
        self.q_des = np.array(self.obs["qpos"][:7], dtype=float)
        self.p_cmd = self.fk(self.q_des)[0]
        self.psi_cmd = -20 * DEG
        self.closure = 0.25
        k = 0
        while self.obs["closure"] < 0.01 and k < 30:
            yield from self.step()
            k += 1
        self.delay = max(0, k - 1) * self.dt

    def check_fingers(self):
        h = np.asarray(self.obs["qpos"][7:14])
        c = self.obs["closure"]
        if not 0.1 < c < 0.4 or abs(c - self.closure) > 0.01:
            return
        idx_bad = abs(h[3] - 3 * c) > 0.7 * 3 * c
        mid_bad = abs(h[5] - 3 * c) > 0.7 * 3 * c
        if idx_bad and not mid_bad:
            self.z_shift = -0.014
        elif mid_bad and not idx_bad:
            self.z_shift = 0.014

    def probe(self):
        """Touch the table with the hand to detect a shoulder-pitch sensor error."""
        psi = 0.0
        py = -0.18
        near = [self.block(c)[0] for c in ("red", "green", "blue") if abs(self.block(c)[1] - py) < 0.08]
        px = float(np.clip(max(near, default=0.0) + 0.15, 0.34, 0.37))
        yield from self.travel(np.array([px, py, 0.96]), psi, tol=0.02, settle=0.3)
        self.check_fingers()
        z0 = self.table + 0.028 + 0.095
        yield from self.move(np.array([px, py, z0]), psi, speed=0.2, tol=0.006, settle=0.6)
        start = {c: self.block(c) for c in ("red", "green", "blue")}
        self.cube_contact = False
        speed = 0.05 if self.delay < 0.1 else 0.035
        z = z0
        base = []
        recent = []
        recent_q = []
        hits = 0
        contact_q = None
        t0 = self.obs["t"]
        while z > self.table - 0.07:
            z -= speed * self.dt
            self.p_cmd = np.array([px, py, z])
            self.q_des = self.ik(self.p_cmd, psi, self.q_des, iters=4)
            yield from self.step()
            o = self.obs
            if any(np.linalg.norm(self.block(c) - start[c]) > 0.008 for c in start):
                # touched a cube instead of the table: stop before pushing it further
                contact_q = np.array(o["qpos"][:7], dtype=float)
                self.cube_contact = True
                break
            if o["t"] - t0 < self.delay + 0.3:
                continue
            q = np.array(o["qpos"][:7], dtype=float)
            qt = np.array(o["arm_target"], dtype=float)
            zq = self.fk(q)[0][2]
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
            vz = float(self.jp[2, self.r.arm_dof_adr] @ o["qvel"][:7])
            res = zq - self.fk(qt)[0][2] + 0.043 * vz
            recent = (recent + [res])[-5:]
            recent_q = (recent_q + [q])[-3:]
            if len(base) < 8:
                base.append(res)
                continue
            # median filter so that sensor noise cannot fake a contact
            if np.median(recent) - np.median(base) > 0.0035:
                hits += 1
                if hits >= 2:
                    contact_q = np.median(recent_q, axis=0)
                    break
            else:
                hits = 0
        if contact_q is not None:
            self.delta = self.fit_delta(contact_q)
        # restart the trajectory from where the arm really is
        self.q_des = self.q_true()
        self.p_cmd, M = self.fk(self.q_des)
        self.psi_cmd = float(np.arctan2(M[1, 0], M[0, 0]))
        up = self.p_cmd.copy()
        up[2] = 0.93
        yield from self.move(up, psi, speed=0.25, tol=0.02, settle=0.3)
        self.bias_on = True

    def clearance(self, q):
        """Smallest height of the hand above whatever is under it (table, cube or bin wall)."""
        self._set(q, self.obs["qpos"][7:14])
        W = np.concatenate([V @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
                            for g, V in self.hand_geoms])
        floor = np.full(len(W), self.table)
        for c in ("red", "green", "blue"):
            b = self.obs["blocks"][c]
            p, a = b["pos"], b["yaw"]
            dx, dy = W[:, 0] - p[0], W[:, 1] - p[1]
            u, v = np.cos(a) * dx + np.sin(a) * dy, -np.sin(a) * dx + np.cos(a) * dy
            on = (np.abs(u) < 0.023) & (np.abs(v) < 0.023)
            floor[on] = np.maximum(floor[on], p[2] + self.half)
        for bx, by in self.r.bin_xy.values():
            r = np.maximum(np.abs(W[:, 0] - bx), np.abs(W[:, 1] - by))
            floor[(r > 0.054) & (r < 0.062)] = self.table + 0.056
        return float(np.min(W[:, 2] - floor))

    def fit_delta(self, q):
        def h(dlt):
            qq = q.copy()
            qq[0] -= dlt
            return self.clearance(qq)
        hc = [(abs(h(c)), c) for c in (0.0, OFFSET_8, -OFFSET_8)]
        print("probe clearances (mm): " + " ".join("%.1f" % (1000 * e) for e, _ in hc))
        if min(hc)[0] < (0.025 if self.cube_contact else 0.016):
            return min(hc)[1]
        if self.cube_contact:
            return 0.0

        def h_table(dlt):
            qq = q.copy()
            qq[0] -= dlt
            return self.lowest_hand_z(qq) - self.table
        ht = [(abs(h_table(c)), c) for c in (0.0, OFFSET_8, -OFFSET_8)]
        if min(ht)[0] < 0.007:
            return min(ht)[1]
        h = h_table
        grid = np.linspace(-0.22, 0.22, 45)
        vals = [h(g) for g in grid]
        roots = []
        for i in range(len(grid) - 1):
            if vals[i] == 0 or vals[i] * vals[i + 1] < 0:
                a, fa, b, fb = grid[i], vals[i], grid[i + 1], vals[i + 1]
                roots.append(a - fa * (b - a) / (fb - fa))
        if roots:
            d = min(roots, key=abs)
        else:
            d = grid[int(np.argmin(np.abs(vals)))]
        print("probe delta estimate (deg): %.2f delay %.2f" % (d / DEG, self.delay))
        for cand in (0.0, OFFSET_8, -OFFSET_8):
            if abs(d - cand) < 0.045:
                return cand
        return float(d)

    def arc_conflict(self, site, R):
        """True if the closing fingers would land on a bin wall or on another cube."""
        others = [self.block(c) for c in ("red", "green", "blue") if c != self.target]
        for xs, ys in ((0.095, -0.028), (0.082, -0.012), (0.068, 0.002)):
            for zs in (-0.036, -0.022, 0.022, 0.036):
                w = site + R @ np.array([xs, ys, zs])
                for bx, by in self.r.bin_xy.values():
                    if (w[2] < self.table + 0.064 and abs(w[0] - bx) < 0.066
                            and abs(w[1] - by) < 0.066):
                        return True
                for o in others:
                    if w[2] < o[2] + 0.03 and np.linalg.norm(w[:2] - o[:2]) < 0.033:
                        return True
        return False

    def choose_grasp(self, pos, yaw, attempt):
        """Return (heading, tilt) for the grasp."""
        others = [self.block(c) for c in ("red", "green", "blue") if c != self.target]
        cands = []
        seen = []
        for k in range(-4, 5):
            psi = wrap(yaw + k * np.pi / 2)
            if not -125 * DEG <= psi <= 115 * DEG or any(abs(wrap(psi - s)) < 0.01 for s in seen):
                continue
            seen.append(psi)
            for beta in (0.0,):
                R = rot_down(psi, beta)
                cost = 0.0
                for dz in (0.01 if beta else 0.004, 0.10):
                    e = self.ik_error(pos + np.array([0, 0, dz]) - R[:, 2] * self.z_shift, psi, beta)
                    cost += min(5.0, 100 * max(0.0, e - 0.004))
                for o in others:
                    rel = R.T @ (o - pos)
                    xs, zs = rel[0], rel[2]
                    if 0.03 < xs < 0.135 and abs(zs) < 0.08:
                        cost += 1.0
                    if -0.105 < xs < -0.02 and abs(zs) < 0.06:
                        cost += 1.0
                gz = 0.01 if beta else 0.004
                off = -R[:, 2] * self.z_shift
                if self.arc_conflict(pos + off + np.array([0, 0, gz]), R):
                    gz += 0.012
                    cost += 0.4
                    if self.arc_conflict(pos + off + np.array([0, 0, gz]), R):
                        cost += 1.6
                if beta:
                    cost += 0.7
                cost += 0.3 * abs(psi)
                cands.append((cost, psi, beta, gz))
        cands.sort()
        i = 0
        if attempt >= 2:
            good = [c for c in cands if c[0] < cands[0][0] + 1.5]
            i = (attempt - 1) % len(good)
        print("grasp heading %.0f tilt %.0f cost %.2f" % (cands[i][1] / DEG, cands[i][2] / DEG, cands[i][0]))
        gz = cands[i][3]
        if attempt % 3 == 2:
            gz += 0.008
        return cands[i][1], cands[i][2], gz

    def place_heading(self, psi_g, goal_xy):
        best = None
        for psi in (psi_g, 0.0, 20 * DEG, -20 * DEG, 45 * DEG, -45 * DEG):
            p = np.array([goal_xy[0], goal_xy[1], 0.86])
            e = max(self.ik_error(p, psi), self.ik_error(p + [0, 0, 0.09], psi))
            if e < 0.006:
                return psi
            if best is None or e < best[0]:
                best = (e, psi)
        return best[1]

    def in_bin(self, p):
        bx, by = self.r.bin_xy[self.dest]
        hs = self.r.bin_inner_half_size
        return abs(p[0] - bx) < hs and abs(p[1] - by) < hs and p[2] < self.table + 0.056

    def holding(self):
        pos = self.site_now()[0]
        b = self.block()
        return b[2] > self.table + 0.06 and np.linalg.norm(b - pos) < 0.09

    def run(self):
        yield from self.startup()
        yield from self.probe()
        attempt = 0
        failures = 0
        while True:
            if self.in_bin(self.block()):
                yield from self.retreat()
                yield from self.wait(1.5)
                if self.in_bin(self.block()):
                    yield from self.wait(1.0)
                    continue
            ok = yield from self.grasp(attempt)
            attempt += 1
            if ok:
                ok = yield from self.place()
            if not ok:
                failures += 1
                print("attempt failed at t=%.1f" % self.obs["t"])
                yield from self.recover(failures)

    def grasp(self, attempt):
        b = self.block()
        yaw = self.obs["blocks"][self.target]["yaw"]
        psi, beta, gz = self.choose_grasp(b, yaw, attempt)
        R = rot_down(psi, beta)
        self.check_fingers()
        off = -R[:, 2] * self.z_shift
        self.closure = 0.12
        above = b + off + [0, 0, 0.105]
        # keep clear of cubes and bin walls while travelling
        if self.p_cmd[2] < 0.93 and np.linalg.norm(self.p_cmd[:2] - above[:2]) > 0.06:
            yield from self.move(np.array([self.p_cmd[0], self.p_cmd[1], 0.95]), self.psi_cmd, speed=0.3,
                                 tol=0.02, settle=0.2, beta=self.beta_cmd)
        yield from self.travel(above, psi, beta=beta)
        self.check_fingers()
        off = -R[:, 2] * self.z_shift
        b = self.block()
        yield from self.move(b + off + [0, 0, 0.10], psi, speed=0.1, tol=0.006, settle=0.5, beta=beta)
        grasp = b + off
        grasp[2] = b[2] + gz
        yield from self.move(grasp, psi, speed=0.18, tol=0.006, settle=0.6, beta=beta)
        # correct any remaining position error against the cube
        b2 = self.block()
        err = self.site_now()[0] - (b2 + off + [0, 0, gz])
        if np.linalg.norm(err[:2]) > 0.006 and np.linalg.norm(err) < 0.04:
            yield from self.move(self.p_cmd - err, psi, speed=0.05, tol=0.005, settle=0.4, beta=beta)
        yield from self.set_closure(1.0, rate=1.3, settle=0.25)
        up = self.p_cmd.copy()
        up[2] = 0.945
        yield from self.move(up, psi, speed=0.22, tol=0.02, settle=0.3, beta=beta)
        return self.holding()

    def place(self):
        bx, by = self.r.bin_xy[self.dest]
        pos, R = self.site_now()
        rel = R.T @ (self.block() - pos)
        psi = self.place_heading(self.psi_cmd, (bx, by))

        def site_for(cube_goal, psi):
            return cube_goal - rot_down(psi) @ rel

        high = np.array([bx, by, self.table + 0.135])
        mid_p = site_for(high, psi)
        mid_p[2] = max(mid_p[2], 0.93)
        yield from self.travel(mid_p, psi, speed=1.1, tol=0.015)
        if not self.holding():
            return False
        # visual servo: remove the remaining error using the cube position
        pos, R = self.site_now()
        rel = R.T @ (self.block() - pos)
        err = high - self.block()
        goal = self.p_cmd + err
        if np.linalg.norm(err[:2]) > 0.012:
            yield from self.move(goal, psi, speed=0.15, tol=0.008, settle=0.4)
        low = np.array([bx, by, self.table + 0.058])
        err = low - self.block()
        yield from self.move(self.p_cmd + err, psi, speed=0.12, tol=0.006, settle=0.5)
        err = low - self.block()
        if np.linalg.norm(err) > 0.012 and np.linalg.norm(err) < 0.08:
            yield from self.move(self.p_cmd + err, psi, speed=0.06, tol=0.005, settle=0.4)
        b = self.block()
        if abs(b[0] - bx) > 0.05 or abs(b[1] - by) > 0.05 or b[2] > self.table + 0.12:
            return False
        yield from self.set_closure(0.2, rate=1.5, settle=0.25)
        yield from self.retreat()
        yield from self.wait(0.8)
        return self.in_bin(self.block())

    def retreat(self):
        up = self.p_cmd.copy()
        up[2] = 0.945
        if self.closure > 0.2:
            yield from self.set_closure(0.2)
        yield from self.move(up, self.psi_cmd, speed=0.2, tol=0.02, settle=0.2, beta=self.beta_cmd)
        yield from self.set_closure(0.0, rate=2.0, settle=0.1)

    def recover(self, failures):
        if self.closure > 0.2:
            yield from self.set_closure(0.2, settle=0.2)
        up = self.p_cmd.copy()
        up[2] = 0.95
        yield from self.move(up, self.psi_cmd, speed=0.25, tol=0.02, settle=0.3, beta=self.beta_cmd)
        yield from self.set_closure(0.25, settle=0.1)
        yield from self.wait(0.2)

    # ------------------------------------------------------------------
    def smooth_blocks(self, obs):
        """Low-pass the cube poses (noise), following real motion immediately."""
        blocks = {}
        for c, b in obs["blocks"].items():
            pos, yaw = np.array(b["pos"], dtype=float), float(b["yaw"])
            old = self.filtered.get(c)
            if old is not None and np.linalg.norm(pos - old[0]) < 0.015:
                pos = old[0] + 0.25 * (pos - old[0])
                q = np.pi / 2
                yaw = old[1] + 0.25 * ((yaw - old[1] + q / 2) % q - q / 2)
            self.filtered[c] = (pos, yaw)
            blocks[c] = dict(b, pos=pos, yaw=yaw)
        return dict(obs, blocks=blocks)

    def act(self, obs):
        self.obs = self.smooth_blocks(obs)
        if self.gen is None:
            self.gen = self.run()
        return next(self.gen)
