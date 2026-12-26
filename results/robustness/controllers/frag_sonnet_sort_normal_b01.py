import numpy as np
import mujoco

# Grasp / motion parameters
P = dict(
    off_x=0.0,      # cube centre relative to grasp site, along site x (m)
    off_z=0.0,      # same along site z
    grasp_dz=0.008, # grasp site height above cube centre
    tilt=0.0,       # downward pitch of the fingers (rad)
    pre_dz=0.09,
    lift_z=0.935,
    release_z=0.856,
    close_time=0.8,
    open_time=0.6,
    speed=0.35,
    pre_close=0.35,  # fingers part-curled during the approach, so they reach less far
)

Q_NOM = np.array([0.2, -0.85, 0.0, 0.2, -0.6, 0.0, -0.2])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot(psi, phi):
    """Palm-down grasp frame: fingers along heading psi, pitched down by phi."""
    cp, sp, cf, sf = np.cos(psi), np.sin(psi), np.cos(phi), np.sin(phi)
    x = np.array([cp * cf, sp * cf, -sf])
    y = np.array([-sf * cp, -sf * sp, -cf])
    return np.column_stack([x, y, np.cross(x, y)])


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.m = robot.model
        self.d = mujoco.MjData(robot.model)
        self.sid = self.m.site(robot.grasp_site).id
        self.jp = np.zeros((3, self.m.nv))
        self.jr = np.zeros((3, self.m.nv))
        self.target = task["target"]
        self.dest = task["destination"]
        self.bin = np.array(robot.bin_xy[self.dest], float)
        self.q_ref = np.array(robot.home_arm, float)
        self.bias = np.zeros(7)
        self.closure = 0.0
        self.state = "init"
        self.t_state = 0.0
        self.est = {}
        self.seg = None
        self.attempts = 0
        self.hold_off = np.zeros(3)
        self.tf = None      # lightly filtered target position, for in-hand checks
        self.lost = 0

    # ---------------------------------------------------------------- kinematics
    def fk(self, q):
        self.d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=12, tol=1e-4, wr=0.3):
        """Damped least squares; joints that would pass a limit are frozen and the rest re-solved."""
        q = q0.copy()
        r = self.r
        for _ in range(iters):
            cp, cR = self.fk(q)
            ep = p - cp
            er = 0.5 * (np.cross(cR[:, 0], R[:, 0]) + np.cross(cR[:, 1], R[:, 1])
                        + np.cross(cR[:, 2], R[:, 2]))
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
            J = np.vstack([self.jp[:, r.arm_dof_adr], wr * self.jr[:, r.arm_dof_adr]])
            e = np.r_[ep, wr * er]
            free = np.ones(7, bool)
            for _k in range(4):
                Jf = J * free
                JJ = Jf.T @ np.linalg.inv(Jf @ Jf.T + 2e-4 * np.eye(6))
                dq = (JJ @ e + (np.eye(7) - JJ @ Jf) @ (0.03 * (Q_NOM - q))) * free
                n = np.abs(dq).max()
                if n > 0.2:
                    dq *= 0.2 / n
                bad = ((q + dq > r.arm_upper) | (q + dq < r.arm_lower)) & free
                if not bad.any():
                    break
                free &= ~bad
            q = np.clip(q + dq, r.arm_lower, r.arm_upper)
            if np.abs(dq).max() < tol:
                break
        return q

    def collision_depth(self):
        """Penetration of the right arm with torso / table / bins at the last fk pose."""
        mujoco.mj_collision(self.m, self.d)
        total = 0.0
        for c in self.d.contact:
            a = self.m.body(self.m.geom_bodyid[c.geom1]).name
            b = self.m.body(self.m.geom_bodyid[c.geom2]).name
            if a.startswith("block") or b.startswith("block") or c.dist >= 0:
                continue
            if a.startswith("right_") != b.startswith("right_"):
                total = max(total, -c.dist)
        return total

    def set_hand(self, closure):
        """Pose the fingers of the private model at a given closure."""
        a, b = np.clip(2 * closure, 0, 1), np.clip(2 * closure - 1, 0, 1)
        self.d.qpos[self.r.hand_qpos_adr] = [0.0, 0.25 - 0.75 * b, -0.4 * b,
                                             1.5 * a, 0.4 * a, 1.5 * a, 0.4 * a]

    def pose_cost(self, p, R, q0, iters=60, wr=0.3):
        q = self.ik(p, R, q0, iters=iters, wr=wr)
        cp, cR = self.fk(q)
        cost = 200 * np.linalg.norm(cp - p) + 2 * np.arccos(np.clip((np.trace(cR.T @ R) - 1) / 2, -1, 1))
        depth = self.collision_depth()
        if depth > 0.001:
            cost += 2.0 + 100 * depth
        margin = np.min(np.minimum(q - self.r.arm_lower, self.r.arm_upper - q)[:4])
        cost += max(0.0, 0.25 - margin) * 2
        return cost, q

    # ---------------------------------------------------------------- sensing
    def update_estimates(self, obs):
        for name, b in obs["blocks"].items():
            pos = np.array(b["pos"], float)
            yaw = float(b["yaw"])
            vec = np.array([np.cos(4 * yaw), np.sin(4 * yaw)])
            e = self.est.get(name)
            if e is None or np.linalg.norm(pos - e["pos"]) > 0.025:
                self.est[name] = {"pos": pos, "vec": vec, "n": 1}
            else:
                # running mean at first (static cube), then slow tracking
                e["n"] += 1
                a = max(1.0 / e["n"], 0.12)
                e["pos"] += a * (pos - e["pos"])
                e["vec"] += a * (vec - e["vec"])

    def block(self, name):
        e = self.est[name]
        return e["pos"], np.arctan2(e["vec"][1], e["vec"][0]) / 4

    # ---------------------------------------------------------------- planning
    def choose_yaw(self):
        pos, yaw = self.block(self.target)
        best = None
        for k in range(-4, 5):
            psi = yaw + k * np.pi / 2
            if not -1.75 <= psi <= 1.75:
                continue
            R = rot(psi, P["tilt"])
            cost = 0.3 * psi ** 2
            # reachability at pre-grasp, grasp and lift
            q = self.r.home_arm.copy()
            g = self.grasp_point(pos, psi)
            for p in (g + [0, 0, P["pre_dz"]], g, np.r_[g[:2], P["lift_z"]]):
                self.set_hand(P["pre_close"])
                c, q = self.pose_cost(p, R, q)
                cost += c
                if p is g:
                    # fingers must not snag a bin wall while they curl
                    for f in (0.0, 0.5):
                        self.set_hand(f)
                        self.fk(q)
                        depth = self.collision_depth()
                        if depth > 0.001:
                            cost += (0.3 if f == 0.0 else 1.0) + 50 * depth
            # clearance to neighbouring cubes
            for name in self.est:
                if name == self.target:
                    continue
                rel = self.block(name)[0] - pos
                xl, zl = rel @ R[:, 0], rel @ R[:, 2]
                for x0, x1, hw in ((-0.075, -0.03, 0.015), (0.0, 0.11, 0.042)):
                    dx = max(x0 - xl, xl - x1, 0)
                    dz = max(abs(zl) - hw, 0)
                    cost += max(0.0, 0.042 - np.hypot(dx, dz)) * 150
            if best is None or cost < best[0]:
                best = (cost, psi)
        return best[1]

    def choose_place_yaw(self, q0):
        """Heading to use over the bin: any is fine for the cube, so take the easiest for the arm."""
        best = None
        for psi in (self.psi, -0.6, -0.3, 0.0, 0.3, 0.6):
            cost = 0.3 * abs(wrap(psi - self.psi))
            q = q0.copy()
            self.set_hand(1.0)
            for z in (P["lift_z"], P["release_z"]):
                c, q = self.pose_cost(np.r_[self.bin, z], rot(psi, P["tilt"]), q, wr=0.1)
                cost += c
            if best is None or cost < best[0]:
                best = (cost, psi)
        return best[1]

    def grasp_point(self, pos, psi):
        R = rot(psi, P["tilt"])
        p = pos - R[:, 0] * P["off_x"] - R[:, 2] * P["off_z"]
        p[2] = max(pos[2], self.r.table_height + self.r.block_half_size) + P["grasp_dz"]
        return p

    def go(self, obs, p, psi, speed=None, min_t=0.24):
        """Start a smooth straight-line segment from the current reference."""
        p0, psi0 = self.p_ref.copy(), self.psi_ref
        p = np.array(p, float)
        speed = speed or P["speed"]
        T = max(np.linalg.norm(p - p0) / speed * 1.4, abs(wrap(psi - psi0)) / 1.8, min_t)
        self.seg = (obs["t"], T, p0, psi0, p, psi0 + wrap(psi - psi0))

    def advance(self, obs):
        t0, T, p0, psi0, p1, psi1 = self.seg
        s = min(1.0, (obs["t"] + self.r.control_dt - t0) / T)
        s = s * s * (3 - 2 * s)
        self.p_ref = p0 + s * (p1 - p0)
        self.psi_ref = psi0 + s * (psi1 - psi0)
        wr = 0.1 if self.state in ("carry", "lower", "open", "retreat") else 0.3
        self.q_ref = self.ik(self.p_ref, rot(self.psi_ref, P["tilt"]), self.q_ref, wr=wr)

    def seg_done(self, obs):
        return obs["t"] >= self.seg[0] + self.seg[1]

    def set_state(self, obs, s):
        self.state = s
        self.t_state = obs["t"]

    def settled(self, obs, tol=0.008, timeout=0.8):
        if not self.seg_done(obs):
            return False
        err = np.linalg.norm(obs["grasp_site_pos"] - self.seg[4])
        still = np.abs(np.array(obs["qvel"][:7], float)).max() < 0.25
        return (err < tol and still) or obs["t"] > self.seg[0] + self.seg[1] + timeout

    def in_bin(self, pos):
        h = self.r.bin_inner_half_size
        return (abs(pos[0] - self.bin[0]) < h and abs(pos[1] - self.bin[1]) < h
                and pos[2] < self.r.table_height + self.r.bin_wall_height + 0.005)

    # ---------------------------------------------------------------- main
    def act(self, obs):
        dt = self.r.control_dt
        site = np.array(obs["grasp_site_pos"], float)
        if self.state in ("init", "approach", "descend", "retreat", "home"):
            self.update_estimates(obs)
        raw = np.array(obs["blocks"][self.target]["pos"], float)
        if self.tf is None or np.linalg.norm(raw - self.tf) > 0.05:
            self.tf = raw
        else:
            self.tf = self.tf + 0.4 * (raw - self.tf)
        tpos = self.tf

        if self.state == "init":
            self.p_ref, R = self.fk(self.q_ref)
            self.psi_ref = np.arctan2(R[1, 0], R[0, 0])
            if obs["t"] >= 0.15:
                self.start_attempt(obs)

        elif self.state == "approach":
            self.closure = min(P["pre_close"], self.closure + dt / P["close_time"])
            pos = self.block(self.target)[0]
            if np.linalg.norm(pos[:2] - self.cube_at_plan[:2]) > 0.015:
                self.start_attempt(obs)
            elif self.settled(obs, 0.015, 0.4):
                self.go(obs, self.grasp_point(pos, self.psi), self.psi, speed=0.2)
                self.set_state(obs, "descend")

        elif self.state == "descend":
            pos = self.block(self.target)[0]
            shift = np.linalg.norm(pos[:2] - self.cube_at_plan[:2])
            if shift > 0.02 and site[2] > pos[2] + 0.04:
                self.start_attempt(obs)
            elif not self.seg_done(obs):
                # keep refining the grasp point while coming down
                g = self.grasp_point(pos, self.psi)
                self.seg = self.seg[:4] + (g,) + self.seg[5:]
            if self.state == "descend" and self.settled(obs, 0.006, 1.0):
                self.set_state(obs, "close")

        elif self.state == "close":
            self.closure = min(1.0, self.closure + dt / P["close_time"])
            if self.closure >= 1.0 and obs["t"] - self.t_state > P["close_time"] + 0.25:
                p = self.p_ref.copy()
                p[2] = P["lift_z"]
                self.go(obs, p, self.psi, speed=0.25)
                self.set_state(obs, "lift")

        elif self.state == "lift":
            if self.settled(obs, 0.02, 0.3):
                if np.linalg.norm(tpos - site) < 0.05 and tpos[2] > self.r.table_height + 0.07:
                    self.hold_off = tpos - site
                    g = np.r_[self.bin - self.hold_off[:2], P["lift_z"]]
                    self.psi_place = self.choose_place_yaw(self.q_ref)
                    self.go(obs, g, self.psi_place)
                    self.set_state(obs, "carry")
                else:
                    self.retry(obs)

        elif self.state in ("carry", "lower"):
            self.lost = self.lost + 1 if np.linalg.norm(tpos - site) > 0.07 else 0
            if self.lost >= 3:
                self.retry(obs)
            else:
                self.hold_off += 0.2 * ((tpos - site) - self.hold_off)
                if self.state == "carry" and self.settled(obs, 0.02, 0.4):
                    g = np.r_[self.bin - self.hold_off[:2], P["release_z"]]
                    self.go(obs, g, self.psi_place, speed=0.2)
                    self.set_state(obs, "lower")
                elif self.state == "lower" and self.seg_done(obs) and self.lost == 0:
                    err = tpos[:2] - self.bin
                    if np.abs(err).max() > 0.012 and obs["t"] - self.seg[0] < self.seg[1] + 1.0:
                        # servo the cube over the bin centre
                        g = self.seg[4].copy()
                        g[:2] -= 0.15 * err
                        base = self.bin - self.hold_off[:2]
                        g[:2] = np.clip(g[:2], base - 0.035, base + 0.035)
                        self.seg = (self.seg[0], self.seg[1], g, self.psi_ref, g, self.psi_ref)
                    else:
                        self.set_state(obs, "open")

        elif self.state == "open":
            self.closure = max(0.0, self.closure - dt / P["open_time"])
            if self.closure <= 0.0 and obs["t"] - self.t_state > P["open_time"] + 0.1:
                p = self.p_ref.copy()
                p[2] = P["lift_z"] + 0.01
                self.go(obs, p, self.psi, speed=0.2)
                self.set_state(obs, "retreat")

        elif self.state == "reopen":
            if self.seg_done(obs) and obs["t"] - self.t_state > 0.6:
                self.est = {}
                self.update_estimates(obs)
                self.start_attempt(obs)

        elif self.state == "unwind":
            step = self.r.home_arm - self.q_ref
            self.q_ref = self.q_ref + np.clip(step, -0.05, 0.05)
            self.closure = 0.0
            if np.abs(step).max() < 0.05:
                self.p_ref, R = self.fk(self.q_ref)
                self.psi_ref = np.arctan2(R[1, 0], R[0, 0])
                self.start_attempt(obs)

        elif self.state == "retreat":
            if self.seg_done(obs) and obs["t"] - self.t_state > 1.2:
                clearly_out = (np.abs(tpos[:2] - self.bin).max() > self.r.bin_inner_half_size + 0.008
                               or tpos[2] > self.r.table_height + self.r.bin_wall_height + 0.015)
                if clearly_out and tpos[2] > self.r.table_height - 0.02:
                    self.start_attempt(obs)

        if self.seg is not None:
            self.advance(obs)

        # integral action removes servo sag / bias
        err = self.q_ref - np.array(obs["qpos"][:7], float)
        if self.seg is not None and self.seg_done(obs):
            # integrate only once the arm has nearly stopped, so lag does not wind it up
            still = np.abs(np.array(obs["qvel"][:7], float)).max() < 0.15
            gain = 0.1 if still else 0.02
            self.bias = np.clip(self.bias + gain * np.clip(err, -0.05, 0.05), -0.12, 0.12)
        cmd = np.clip(self.q_ref + self.bias, self.r.arm_lower, self.r.arm_upper)
        return np.r_[cmd, self.closure]

    def start_attempt(self, obs):
        cp = self.fk(self.q_ref)[0]
        if np.linalg.norm(cp - self.p_ref) > 0.04 or self.collision_depth() > 0.012:
            # the arm has ended up in an awkward posture: unwind to the start pose first
            self.seg = None
            self.set_state(obs, "unwind")
            return
        self.psi = self.choose_yaw()
        pos = self.block(self.target)[0]
        self.cube_at_plan = pos.copy()
        g = self.grasp_point(pos, self.psi) + [0, 0, P["pre_dz"]]
        if self.p_ref[2] < g[2] - 0.02 and np.linalg.norm(self.p_ref[:2] - g[:2]) > 0.03:
            g[2] = max(g[2], 0.93)
        self.go(obs, g, self.psi)
        self.set_state(obs, "approach")

    def retry(self, obs):
        self.attempts += 1
        self.lost = 0
        self.est = {}
        self.update_estimates(obs)
        self.closure = 0.0
        p = self.p_ref.copy()
        p[2] = max(p[2], 0.93)
        self.go(obs, p, self.psi_ref)
        self.set_state(obs, "home")
        self.state = "reopen"
