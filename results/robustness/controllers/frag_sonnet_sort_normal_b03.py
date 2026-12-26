"""Scripted pick-and-place controller: top-down pinch with closed-loop checks."""
import numpy as np
import mujoco

P = dict(
    dx=-0.015,         # grasp site offset from cube centre along the finger direction
    dy=0.0,            # offset along the hand side axis
    dz=0.013,          # grasp site height above cube centre
    tilts=(0.0, 0.15, 0.3, 0.45),  # candidate finger pitches (rad); steep ones grip poorly
    hover=0.095,       # pre-grasp height above cube centre
    carry_z=0.93,      # travel height of the grasp site
    release_z=0.866,   # grasp site height when releasing over the bin
    close_time=1.0,
    psi_left=0.25,     # hand heading over each bin
    psi_right=-0.35,
)


def smooth(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def hand_rot(psi, tilt):
    """Palm-down hand orientation with fingers heading psi, pitched down by tilt."""
    c, s = np.cos(psi), np.sin(psi)
    x = np.array([c * np.cos(tilt), s * np.cos(tilt), -np.sin(tilt)])
    y = np.array([-c * np.sin(tilt), -s * np.sin(tilt), -np.cos(tilt)])
    return np.column_stack([x, y, np.cross(x, y)])


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.P = dict(P)
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.dt = robot.control_dt
        self.target = task["target"]
        self.bin = np.array(robot.bin_xy[task["destination"]], float)
        self.table = robot.table_height
        self.half = robot.block_half_size
        self.gen = None
        self.q_des = None
        self.integ = np.zeros(7)
        self.tilt = 0.0
        self.joint_mode = False
        self.hist = []
        self.failed = []
        # keep the elbow out: a larger shoulder roll puts the upper arm into the torso
        self.q_hi = np.array(robot.arm_upper, float)
        self.q_hi[1] = -0.02

    # ---------------- kinematics ----------------
    def ik(self, p, R, q0, iters=12, rw=0.25, null=0.03):
        m, d, r = self.m, self.d, self.r
        q = q0.copy()
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[r.arm_qpos_adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            Rc = d.site_xmat[self.sid].reshape(3, 3)
            ep = p - d.site_xpos[self.sid]
            er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
            e = np.r_[ep, rw * er]
            n = np.linalg.norm(e)
            if n < 5e-4:
                break
            if n > 0.08:
                e *= 0.08 / n
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.vstack([jp[:, r.arm_dof_adr], rw * jr[:, r.arm_dof_adr]])
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (null * (r.home_arm - q))
            q = np.clip(q + dq, r.arm_lower, self.q_hi)
        return q

    def self_collides(self, q):
        """True if this arm pose touches the torso or pelvis."""
        m, d = self.m, self.d
        d.qpos[:] = self.obs["kin"].qpos
        d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        for k in range(d.ncon):
            c = d.contact[k]
            for g in (c.geom1, c.geom2):
                if m.body(int(m.geom_bodyid[g])).name in ("torso_link", "pelvis", "waist_roll_link"):
                    return True
        return False

    def solve(self, p, psi, tilt):
        """IK from several seeds. Returns (badness, q); badness 0 = exact and collision free."""
        R = hand_rot(psi, tilt)
        rng = np.random.default_rng(0)
        best = None
        for i in range(4):
            q0 = self.r.home_arm if i == 0 else rng.uniform(self.r.arm_lower, self.q_hi)
            q = self.ik(p, R, q0, iters=70)
            self.d.qpos[self.r.arm_qpos_adr] = q
            mujoco.mj_kinematics(self.m, self.d)
            Rc = self.d.site_xmat[self.sid].reshape(3, 3)
            ang = np.arccos(np.clip((np.trace(Rc.T @ R) - 1) / 2, -1, 1))
            dist = np.linalg.norm(p - self.d.site_xpos[self.sid])
            bad = 60 * max(0.0, dist - 0.003) + 4 * max(0.0, ang - 0.04)
            if self.self_collides(q):
                bad += 5.0
            if best is None or bad < best[0] - 1e-9:
                best = (bad, q)
            if best[0] == 0.0:
                break
        return best

    # ---------------- perception ----------------
    def block(self, obs, name):
        """Median-filtered cube position and yaw (robust to sensor noise)."""
        rows = self.hist[-8:]
        pos = np.median([h[name][0] for h in rows], axis=0)
        z4 = np.mean([np.exp(4j * h[name][1]) for h in rows])
        return pos, float(np.angle(z4) / 4)

    def cube_now(self, n=3):
        return np.median([h[self.target][0] for h in self.hist[-n:]], axis=0)

    def held(self):
        c = self.cube_now()
        return (np.linalg.norm(c - self.obs["grasp_site_pos"]) < 0.055
                and c[2] > self.table + self.half + 0.012)

    def in_bin(self, pos):
        h = self.r.bin_inner_half_size
        return np.all(np.abs(pos[:2] - self.bin) < h) and pos[2] < self.table + self.r.bin_wall_height

    # ---------------- planning ----------------
    def grasp_point(self, pos, psi):
        fwd = np.array([np.cos(psi), np.sin(psi), 0.0])
        side = np.array([-np.sin(psi), np.cos(psi), 0.0])
        g = np.array(pos) + self.P["dx"] * fwd + self.P["dy"] * side + [0, 0, self.P["dz"]]
        g[2] = max(g[2], self.table + self.half + 0.004)
        return g

    def choose_grasp(self, obs, pos, yaw):
        """Pick the grasp heading and hand pitch; returns (psi, tilt, q_above)."""
        best = None
        others = [self.block(obs, n)[0] for n in ("red", "green", "blue") if n != self.target]
        headings = [wrap(yaw + k * np.pi / 2) for k in range(-2, 3)]
        headings = [h for h in headings if abs(h) <= np.radians(80)]
        headings.sort(key=lambda h: abs(h + 0.05))
        for tilt in self.P["tilts"]:
            for psi in headings:
                fwd = np.array([np.cos(psi), np.sin(psi)])
                cost = 5.0 * tilt + 0.4 * abs(psi + 0.05)
                # change approach after a failed attempt
                cost += 0.6 * sum(abs(wrap(psi - f)) < 0.5 for f in self.failed)
                # keep the thumb (behind the cube) and fingers (in front) away from neighbours
                for o in others:
                    rel = o[:2] - pos[:2]
                    along = float(rel @ fwd)
                    side = abs(float(rel @ np.array([-fwd[1], fwd[0]])))
                    if -0.11 < along < 0.0 and side < 0.048:
                        cost += 2.0
                    elif 0.0 < along < 0.11 and side < 0.07:
                        cost += 0.4
                if best is not None and cost >= best[0]:
                    continue
                gp = self.grasp_point(pos, psi)
                above = gp.copy()
                above[2] = pos[2] + self.P["hover"]
                bad, qg = self.solve(gp, psi, tilt)
                cost += bad
                if best is not None and cost >= best[0]:
                    continue
                # hover pose on the same arm branch as the grasp pose
                qa = self.ik(above, hand_rot(psi, tilt), qg, iters=60)
                if self.self_collides(qa):
                    cost += 3.0
                margin = np.min(np.minimum(qg - self.r.arm_lower, self.r.arm_upper - qg)[:4])
                cost += 0.5 * max(0.0, 0.1 - margin)
                if best is None or cost < best[0]:
                    best = (cost, psi, tilt, qa)
        return best[1], best[2], best[3]

    # ---------------- motion primitives (generators) ----------------
    def move(self, p, psi, speed=0.3, wspeed=1.6, settle=0.0, tol=0.006, guard=None, tilt=None):
        """Straight-line Cartesian move of the grasp site."""
        p = np.array(p, float)
        p0, psi0, tilt0 = self.cmd_p.copy(), self.cmd_psi, self.tilt
        tilt1 = tilt0 if tilt is None else tilt
        dpsi = wrap(psi - psi0)
        T = max(np.linalg.norm(p - p0) / speed * 1.5, abs(dpsi) / wspeed * 1.5, 0.2)
        n = int(np.ceil(T / self.dt))
        u = 0.0
        while u < 1.0 - 1e-9:
            du = 1.0 / n
            for _ in range(4):
                s = smooth(u + du)
                pt = p0 + s * (p - p0)
                ps = psi0 + s * dpsi
                tl = tilt0 + s * (tilt1 - tilt0)
                q = self.ik(pt, hand_rot(ps, tl), self.q_des)
                # slow down rather than let the joint speed limit bend the path
                if np.max(np.abs(q - self.q_des)) <= 0.065:
                    break
                du *= 0.55
            u = min(1.0, u + du)
            self.cmd_p, self.cmd_psi, self.tilt = pt, ps, tl
            yield
            if guard is not None and not guard():
                return
        waited = 0.0
        while True:
            err = np.linalg.norm(self.obs["grasp_site_pos"] - p)
            if waited >= settle and (err < tol or waited > settle + 0.5):
                return
            waited += self.dt
            yield

    def move_joints(self, q1, p, psi, tilt):
        """Joint-space move to a planned pose (free space only)."""
        q0 = self.q_des.copy()
        T = max(np.max(np.abs(q1 - q0)) * 1.875 / 1.4, 0.3)
        n = int(np.ceil(T / self.dt))
        self.joint_mode = True
        for i in range(1, n + 1):
            self.q_des = q0 + smooth(i / n) * (q1 - q0)
            self.cmd_p, self.cmd_psi, self.tilt = p.copy(), psi, tilt
            yield
        self.joint_mode = False

    def ramp_closure(self, c1, duration):
        c0 = self.closure
        n = max(1, int(round(duration / self.dt)))
        for i in range(1, n + 1):
            self.closure = c0 + (c1 - c0) * i / n
            yield

    def wait(self, duration):
        for _ in range(int(round(duration / self.dt))):
            yield

    # ---------------- task script ----------------
    def script(self):
        attempt = 0
        yield from self.wait(0.16)
        while True:
            pos, yaw = self.block(self.obs, self.target)
            if self.in_bin(pos):
                yield from self.ramp_closure(0.0, 0.2)
                yield from self.wait(1.0)
                continue
            if pos[2] < self.table - 0.05:
                yield from self.wait(1.0)
                continue
            yield from self.pick_and_place(attempt, pos, yaw)
            attempt += 1

    def pick_and_place(self, attempt, pos, yaw):
        P_ = self.P
        # retries use slightly different grasp offsets
        jx, jz = [(0, 0), (0.008, 0), (-0.008, 0), (0.004, -0.006), (-0.004, 0.006)][attempt % 5]
        base = (P["dx"], P["dz"])
        P_["dx"], P_["dz"] = base[0] + jx, base[1] + jz

        # lift clear before travelling if the hand is low
        if self.cmd_p[2] < pos[2] + P_["hover"] - 0.01:
            up = self.cmd_p.copy()
            up[2] = P_["carry_z"]
            yield from self.move(up, self.cmd_psi, speed=0.25)
        psi, tilt, q_above = self.choose_grasp(self.obs, pos, yaw)
        above = self.grasp_point(pos, psi)
        above[2] = pos[2] + P_["hover"]
        yield from self.move_joints(q_above, above, psi, tilt)
        heading = psi

        # refine the target just before descending
        for _ in range(2):
            pos, yaw = self.block(self.obs, self.target)
            psi = psi + wrap(4 * (yaw - psi)) / 4
            gp = self.grasp_point(pos, psi)
            above = gp.copy()
            above[2] = pos[2] + P_["hover"]
            yield from self.move(above, psi, speed=0.2, settle=0.08, tol=0.005)
        yield from self.move(gp, psi, speed=0.16, settle=0.12, tol=0.004)
        yield from self.ramp_closure(1.0, P_["close_time"])
        yield from self.wait(0.2)
        P_["dx"], P_["dz"] = base

        up = self.cmd_p.copy()
        up[2] = P_["carry_z"]
        yield from self.move(up, psi, speed=0.22)
        if not self.held():
            self.failed.append(heading)
            yield from self.ramp_closure(0.0, 0.3)
            return

        # carry to the bin, keeping the held cube (not the hand) over the bin centre
        psib = P_["psi_left"] if self.bin[1] > -0.15 else P_["psi_right"]
        off = self.obs["grasp_site_pos"] - self.cube_now()
        off_h = hand_rot(self.cmd_psi, self.tilt).T @ off
        goal = np.r_[self.bin, P_["carry_z"]]
        goal[:2] += (hand_rot(psib, 0) @ off_h)[:2]
        yield from self.move(goal, psib, speed=0.35, guard=self.held, tilt=0.0)
        if not self.held():
            yield from self.ramp_closure(0.0, 0.3)
            return

        # measured correction, then lower
        goal[:2] += np.clip(self.bin - self.cube_now()[:2], -0.04, 0.04)
        goal[2] = P_["release_z"]
        yield from self.move(goal, psib, speed=0.15, settle=0.12, guard=self.held)
        corr = self.bin - self.cube_now(5)[:2]
        if self.held() and np.linalg.norm(corr) > 0.012:
            goal[:2] += np.clip(corr, -0.03, 0.03)
            yield from self.move(goal, psib, speed=0.08, settle=0.08)
        yield from self.ramp_closure(0.0, 0.6)
        yield from self.wait(0.2)
        up = goal.copy()
        up[2] = P_["carry_z"] + 0.01
        yield from self.move(up, psib, speed=0.2)
        yield from self.wait(0.8)

    # ---------------- main ----------------
    def act(self, obs):
        self.obs = obs
        self.hist.append({n: (np.array(b["pos"], float), float(b["yaw"])) for n, b in obs["blocks"].items()})
        del self.hist[:-20]
        if self.gen is None:
            self.cmd_p = np.array(obs["grasp_site_pos"], float)
            x = obs["grasp_site_mat"][:, 0]
            self.cmd_psi = float(np.arctan2(x[1], x[0]))
            self.closure = 0.0
            self.q_des = np.array(obs["arm_target"], float)
            self.gen = self.script()
        prev_p = self.cmd_p.copy()
        next(self.gen)
        if not self.joint_mode:
            self.q_des = self.ik(self.cmd_p, hand_rot(self.cmd_psi, self.tilt), self.q_des)
            # integral trim against steady-state servo error (only when nearly still)
            if np.linalg.norm(self.cmd_p - prev_p) < 0.002:
                err = self.q_des - np.array(obs["qpos"][:7])
                if np.max(np.abs(err)) < 0.08:
                    self.integ = np.clip(self.integ + 0.08 * err, -0.08, 0.08)
        return np.r_[self.q_des + self.integ, self.closure]
