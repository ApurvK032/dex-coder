"""Scripted pick-and-place: plan arm postures with IK, follow Cartesian paths, verify, retry."""
import numpy as np
import mujoco

COLORS = ("red", "green", "blue")
P = dict(
    dx=-0.004,        # grasp site offset from cube centre along site x (toward fingers)
    dz=0.012,         # grasp site height above cube centre
    hover_z=0.91,
    transit_z=0.925,
    release_z=0.860,  # high enough that the opening thumb clears the bin rim
    close_rate=0.04,
    open_rate=0.04,
    v=0.28,           # cartesian speed with an empty hand (m/s)
    v_fine=0.12,
    v_carry=0.14,     # speed while holding the cube
    v_lift=0.15,
)


def rot_top(psi):
    """Palm down, fingers heading psi."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, 0.0, -s], [s, 0.0, c], [0.0, -1.0, 0.0]])


def wrap(a, period=2 * np.pi):
    return (a + period / 2) % period - period / 2


def quat_face_yaw(q):
    """Direction (mod 90 deg) of the horizontal face normals of a cube."""
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float) / max(np.linalg.norm(q), 1e-9))
    m = m.reshape(3, 3)
    up = int(np.argmax(np.abs(m[2])))
    a = m[:, (up + 1) % 3]
    return np.arctan2(a[1], a[0])


def rot_err(C, R):
    return 0.5 * (np.cross(C[:, 0], R[:, 0]) + np.cross(C[:, 1], R[:, 1])
                  + np.cross(C[:, 2], R[:, 2]))


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.target = task["target"]
        self.dest = np.array(robot.bin_xy[task["destination"]], float)
        self.q_cmd = np.array(robot.home_arm, float)
        self.closure = 0.0
        self.phase = None
        self.blocks = {}
        self.psi = 0.0
        self.ppsi = 0.0
        self.attempts = 0
        self.failed = []
        self.delta = 0.0
        self.dz = P["dz"]
        self.lat = 0.0
        self.integ = np.zeros(3)
        self.jp = np.zeros((3, self.m.nv))
        self.jr = np.zeros((3, self.m.nv))
        self.lo = robot.arm_lower + 0.02
        self.hi = robot.arm_upper - 0.02
        # preferred postures (elbow kept out of the torso)
        self.refs = [np.array([0.2, -0.6, 0.3, 0.4, -0.5, 0.0, 0.0]),
                     np.array([-0.3, -0.4, 0.0, 0.6, 0.0, 0.0, 0.0]),
                     np.array(robot.home_arm, float)]
        self.arm_bodies = set()
        for i in range(self.m.nbody):
            n = self.m.body(i).name
            if n.startswith("right_") and any(k in n for k in ("shoulder_yaw", "elbow", "wrist", "hand")):
                self.arm_bodies.add(i)
        self.block_bodies = {self.m.body("block_" + c).id for c in COLORS}

    # ---------------- kinematics ----------------
    def fk(self, q):
        self.d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid], self.d.site_xmat[self.sid].reshape(3, 3)

    def ik(self, p, R, q0, iters, ref=None, gain=0.0):
        r = self.r
        q = q0.copy()
        for i in range(iters):
            pos, C = self.fk(q)
            ep = p - pos
            er = rot_err(C, R)
            g = gain if i < 0.6 * iters else 0.0
            if g == 0.0 and ep @ ep < 2.5e-7 and er @ er < 4e-5:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
            J = np.vstack([self.jp[:, r.arm_dof_adr], 0.3 * self.jr[:, r.arm_dof_adr]])
            Jp = J.T @ np.linalg.inv(J @ J.T + 2e-5 * np.eye(6))
            dq = Jp @ np.r_[ep, 0.3 * er]
            if g:
                dq += (np.eye(7) - Jp @ J) @ (g * (ref - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return q

    def collides(self, q):
        self.d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_forward(self.m, self.d)
        for i in range(self.d.ncon):
            g = self.d.contact[i].geom
            a, b = self.m.geom_bodyid[g[0]], self.m.geom_bodyid[g[1]]
            if a in self.block_bodies or b in self.block_bodies:
                continue
            if (a in self.arm_bodies) != (b in self.arm_bodies):
                return True
        return False

    def cost_of(self, q, p, R):
        pos, C = self.fk(q)
        err = np.linalg.norm(p - pos) + 0.08 * np.linalg.norm(rot_err(C, R))
        cost = 60 * max(err - 0.004, 0)
        margin = np.minimum(q - self.r.arm_lower, self.r.arm_upper - q).min()
        cost += 2 * max(0.15 - margin, 0)
        if self.collides(q):
            cost += 1.0
        return cost

    def solve(self, p, psi, warm=None):
        """IK for a top-down pose; returns (q, cost)."""
        R = rot_top(psi)
        best = None
        tries = [(ref, ref) for ref in self.refs]
        if warm is not None:
            tries.insert(0, (warm, warm))
        for q0, ref in tries:
            q = self.ik(p, R, q0, 50, ref, 0.1)
            c = self.cost_of(q, p, R)
            if best is None or c < best[1]:
                best = (q, c)
            if c <= 0.02:
                break
        return best

    # ---------------- planning ----------------
    def grasp_pose(self, psi):
        tp = self.blocks[self.target][0]
        x = np.array([np.cos(psi), np.sin(psi), 0.0])
        side = np.array([-x[1], x[0], 0.0])
        return tp + P["dx"] * x + self.lat * side + [0, 0, self.dz]

    def gap(self, pt, color):
        """Horizontal distance from a point to another cube's footprint."""
        pos, yaw = self.blocks[color]
        d = pt - pos[:2]
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
        return np.linalg.norm(np.maximum(np.abs(local) - 0.025, 0))

    def clearance_cost(self, psi, lat):
        """Penalty for the thumb or the closing fingers meeting cubes or bin walls."""
        tp = self.blocks[self.target][0]
        x = np.array([np.cos(psi), np.sin(psi)])
        side = np.array([-x[1], x[0]])
        base = tp[:2] + lat * side
        thumb = base - 0.05 * x
        tips = [base + a * x + s * 0.03 * side for a in (0.05, 0.07, 0.088) for s in (-1, 1)]
        cost = 0.0
        for c in COLORS:
            if c != self.target:
                cost += 40 * max(0.022 - self.gap(thumb, c), 0)
                cost += 40 * max(0.02 - min(self.gap(tip, c) for tip in tips), 0)
        for b in self.r.bin_xy.values():
            for pt in tips[4:] + [thumb]:
                cost += 30 * max(0.07 - np.abs(pt - np.array(b)).max(), 0)
        return cost

    def plan_pick(self):
        """Choose wrist heading: a cube face (or slightly off it) that is clear and reachable."""
        tyaw = self.blocks[self.target][1]
        cands = []
        for k in range(-3, 4):
            face = wrap(tyaw, np.pi / 2) + k * np.pi / 2
            for delta, lat_sign in ((0, 0), (0, 1), (0, -1), (0.2, 0), (-0.2, 0)):
                psi = face + delta
                lat = 0.008 * lat_sign
                if not np.radians(-80) <= psi <= np.radians(120):
                    continue
                cost = 0.1 * abs(psi - 0.2) + 0.6 * abs(delta) + 8 * abs(lat)
                cost += self.clearance_cost(psi, lat)
                for f in self.failed:
                    if abs(wrap(psi - f)) < 0.3:
                        cost += 0.3
                cands.append((cost, psi, delta, lat))
        best = None
        for pre, psi, delta, lat in sorted(cands):
            if best is not None and pre >= best[0]:
                break
            self.lat = lat
            g = self.grasp_pose(psi)
            qg, c1 = self.solve(g, psi)
            qh, c2 = self.solve(np.array([g[0], g[1], P["hover_z"]]), psi, warm=qg)
            total = pre + c1 + c2
            if best is None or total < best[0]:
                best = (total, psi, qg, qh, delta, lat)
        _, self.psi, self.q_grasp, self.q_hover, self.delta, self.lat = best
        # grasp higher where the closing fingers would meet a wall or a cube
        high = self.clearance_cost(self.psi, self.lat) > 0.15
        if len(self.failed) % 2 == 1:
            high = not high
        self.dz = P["dz"] + (0.01 if high else 0.0)

    def plan_place(self):
        best = None
        for deg in (-15, -30, 0, 15, -45, 30, 45, 60, -60):
            psi = np.radians(deg)
            pre = 0.1 * abs(wrap(psi - self.psi))
            if best is not None and pre >= best[0]:
                continue
            qr, c1 = self.solve(np.array([self.dest[0], self.dest[1], P["release_z"]]), psi)
            qt, c2 = self.solve(np.array([self.dest[0], self.dest[1], P["transit_z"]]), psi, warm=qr)
            total = pre + c1 + c2
            if best is None or total < best[0]:
                best = (total, psi, qr, qt)
        _, self.ppsi, self.q_release, self.q_transit = best

    # ---------------- motion ----------------
    def start(self, phase, t):
        self.phase = phase
        self.t0 = t
        self.p0 = None

    def follow(self, t, p1, psi1, q1, speed, wspeed=2.0):
        """Straight-line move of the site; posture blends toward q1 (null space)."""
        if self.p0 is None:
            pos, C = self.fk(self.q_cmd)
            self.p0 = pos.copy() - self.integ
            self.psi0 = np.arctan2(C[1, 0], C[0, 0])
            self.q0 = self.q_cmd.copy()
            dist = np.linalg.norm(p1 - self.p0)
            self.T = max(dist / speed, abs(wrap(psi1 - self.psi0)) / wspeed,
                         np.abs(q1 - self.q0).max() / (wspeed * 0.7), 0.2) + 0.1
        s = min((t - self.t0 + self.r.control_dt) / self.T, 1.0)
        s = s * s * (3 - 2 * s) * 0.7 + 0.3 * s
        p = self.p0 + s * (p1 - self.p0)
        psi = self.psi0 + s * wrap(psi1 - self.psi0)
        qref = self.q0 + s * (q1 - self.q0)
        q = self.ik(p + self.integ, rot_top(psi), qref, 10)
        self.q_cmd = self.q_cmd + np.clip(q - self.q_cmd, -0.08, 0.08)
        return s >= 1.0

    def hold(self, p, psi):
        q = self.ik(p + self.integ, rot_top(psi), self.q_cmd, 4)
        self.q_cmd = self.q_cmd + np.clip(q - self.q_cmd, -0.08, 0.08)

    def integrate(self, p_des, obs, gain=0.12):
        err = p_des - np.asarray(obs["grasp_site_pos"])
        if np.linalg.norm(err) < 0.05:
            self.integ = np.clip(self.integ + gain * err, -0.03, 0.03)

    def track_blocks(self, obs):
        for c in COLORS:
            b = obs["blocks"][c]
            pos = np.array(b["pos"], float)
            yaw = quat_face_yaw(b["quat"])
            if c not in self.blocks:
                self.blocks[c] = (pos, yaw)
                continue
            old, oy = self.blocks[c]
            a = 0.25 if np.linalg.norm(pos - old) < 0.012 else 1.0
            ny = oy + a * wrap(yaw - oy, np.pi / 2)
            self.blocks[c] = (old + a * (pos - old), ny)

    def hand_offset(self, obs):
        """Cube position relative to the grasp site, in the wrist-yaw frame."""
        C = np.asarray(obs["grasp_site_mat"])
        psi = np.arctan2(C[1, 0], C[0, 0])
        d = np.asarray(obs["blocks"][self.target]["pos"]) - np.asarray(obs["grasp_site_pos"])
        c, s = np.cos(psi), np.sin(psi)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])

    def retry(self, t):
        self.attempts += 1
        if self.phase == "lift":
            self.failed.append(self.psi)
        print("retry at t=%.2f from %s, cube %s" % (
            t, self.phase, np.round(self.blocks[self.target][0], 3)))
        self.start("open_up", t)

    def in_bin(self, pos):
        d = np.abs(pos[:2] - self.dest)
        return d.max() < self.r.bin_inner_half_size and pos[2] < 0.84

    # ---------------- main ----------------
    def act(self, obs):
        t = obs["t"]
        self.track_blocks(obs)
        tp, tyaw = self.blocks[self.target]
        site = np.asarray(obs["grasp_site_pos"], float)
        raw = np.asarray(obs["blocks"][self.target]["pos"], float)
        if self.phase is None:
            self.d.qpos[:] = obs["kin"].qpos
            self.plan_pick()
            self.start("hover", t)
        ph = self.phase
        el = t - self.t0

        if ph in ("hover", "descend"):
            # stay aligned with the cube faces
            self.psi += wrap(tyaw + self.delta - self.psi, np.pi / 2)
            grasp = self.grasp_pose(self.psi)

        if ph == "hover":
            goal = np.array([grasp[0], grasp[1], P["hover_z"]])
            self.closure = max(self.closure - 0.08, 0.0)
            if self.follow(t, goal, self.psi, self.q_hover, P["v"]):
                self.integrate(goal, obs)
                if (np.linalg.norm(site - goal) < 0.012 and el > self.T + 0.1) or el > self.T + 1.0:
                    self.start("descend", t)

        elif ph == "descend":
            if self.follow(t, grasp, self.psi, self.q_grasp, P["v_fine"]):
                self.integrate(grasp, obs)
                e = site - grasp
                if (np.linalg.norm(e[:2]) < 0.006 and abs(e[2]) < 0.008 and el > self.T + 0.1) \
                        or el > self.T + 1.2:
                    self.grasp_cmd = grasp.copy()
                    self.start("close", t)

        elif ph == "close":
            self.closure = min(self.closure + P["close_rate"], 1.0)
            if self.closure >= 1.0 and el > self.r.control_dt / P["close_rate"] + 0.25:
                self.plan_place()
                g = self.grasp_cmd
                self.q_lift = self.solve(np.array([g[0], g[1], P["transit_z"]]), self.psi,
                                         warm=self.q_hover)[0]
                self.start("lift", t)

        elif ph == "lift":
            goal = np.array([self.grasp_cmd[0], self.grasp_cmd[1], P["transit_z"]])
            if self.follow(t, goal, self.psi, self.q_lift, P["v_lift"]) and el > self.T + 0.15:
                if raw[2] > 0.86 and np.linalg.norm(raw - site) < 0.06:
                    self.offset = self.hand_offset(obs)
                    self.start("transport", t)
                else:
                    self.retry(t)

        elif ph in ("transport", "lower"):
            if np.linalg.norm(raw - site) > 0.075:
                self.retry(t)
            else:
                # where the site must be so the held cube is over the bin centre
                self.offset += 0.15 * (self.hand_offset(obs) - self.offset)
                c, s = np.cos(self.ppsi), np.sin(self.ppsi)
                xy = self.dest - np.array([[c, -s], [s, c]]) @ self.offset[:2]
                if ph == "transport":
                    goal = np.array([xy[0], xy[1], P["transit_z"]])
                    if self.follow(t, goal, self.ppsi, self.q_transit, P["v_carry"], 1.2):
                        self.integrate(goal, obs)
                        if (np.linalg.norm(raw[:2] - self.dest) < 0.012 and el > self.T + 0.1) \
                                or el > self.T + 1.0:
                            self.start("lower", t)
                else:
                    goal = np.array([xy[0], xy[1], P["release_z"]])
                    if self.follow(t, goal, self.ppsi, self.q_release, P["v_fine"]):
                        self.integrate(goal, obs)
                        if (np.linalg.norm(raw[:2] - self.dest) < 0.015
                                and site[2] < P["release_z"] + 0.012 and el > self.T + 0.1) \
                                or el > self.T + 1.2:
                            # never let go unless the cube is really over the bin
                            if np.abs(raw[:2] - self.dest).max() < 0.04 or el > self.T + 3.0:
                                self.release_cmd = goal.copy()
                                self.start("release", t)

        elif ph == "release":
            self.closure = max(self.closure - P["open_rate"], 0.0)
            if self.closure <= 0.0 and el > self.r.control_dt / P["open_rate"] + 0.1:
                self.start("retreat", t)

        elif ph == "retreat":
            if self.p0 is None:
                # straight up from wherever the hand was commanded
                pos, C = self.fk(self.q_cmd)
                self.up = np.array([pos[0], pos[1], 0.945]) - [self.integ[0], self.integ[1], 0]
                self.up_psi = np.arctan2(C[1, 0], C[0, 0])
                self.up_q = self.q_cmd.copy()
            if self.follow(t, self.up, self.up_psi, self.up_q, 0.15) and el > self.T + 1.2:
                if not self.in_bin(raw):
                    self.retry(t)

        elif ph == "open_up":
            # let go, then rise straight up before trying again
            self.closure = max(self.closure - 0.06, 0.0)
            if self.closure <= 0.3:
                if self.p0 is None:
                    pos, C = self.fk(self.q_cmd)
                    self.up = np.array([pos[0], pos[1], max(pos[2] + 0.02, 0.93)]) - self.integ
                    self.up_psi = np.arctan2(C[1, 0], C[0, 0])
                    self.up_q = self.q_cmd.copy()
                    self.t0 = t
                if self.follow(t, self.up, self.up_psi, self.up_q, 0.15) and self.closure <= 0.0:
                    self.plan_pick()
                    self.start("hover", t)

        return np.r_[self.q_cmd, self.closure]
