import copy
import numpy as np
import mujoco

# Grasp parameters (site frame: x along fingers, y out of palm)
GRASP_OX = 0.000      # site offset from cube centre along heading (m)
GRASP_DZ = 0.003      # site height above cube centre when grasping (lower = steadier hold)
GRASP_OZ = 0.0        # sideways site offset from cube centre (m)
TRAVEL_Z = 0.920
PRESHAPE = 0.25       # fingers partly curled while approaching
BH = 0.025
DEG = np.pi / 180
COLORS = ("red", "green", "blue")


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def cube_heading(quat):
    """Heading (mod 90 deg) of a cube resting on any face."""
    R = np.zeros(9)
    q = np.asarray(quat, float)
    q = q / max(np.linalg.norm(q), 1e-9)
    mujoco.mju_quat2Mat(R, q)
    R = R.reshape(3, 3)
    col = int(np.argmin(np.abs(R[2, :])))
    return float(np.arctan2(R[1, col], R[0, col]))


def xhat(psi):
    return np.array([np.cos(psi), np.sin(psi), 0.0])


def zhat(psi):
    return np.array([-np.sin(psi), np.cos(psi), 0.0])


def heading_R(psi):
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([xhat(psi), y, zhat(psi)])


def hand_q(c):
    a = min(c, 0.5) / 0.5
    b = max(c - 0.5, 0.0) / 0.5
    return np.array([0.0, 0.25 - 0.75 * b, -0.4 * b, 1.5 * a, 0.4 * a, 1.5 * a, 0.4 * a])


class Controller:
    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.m = copy.copy(robot.model)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.sid = m.site(robot.grasp_site).id
        self.adr = np.asarray(robot.arm_qpos_adr)
        self.hadr = np.asarray(robot.hand_qpos_adr)
        self.dadr = np.asarray(robot.arm_dof_adr)
        self.dt = robot.control_dt
        self.target = task["target"]
        self.dest = task["destination"]
        self.state = None
        self.blocks = {}
        self.q = None
        self.ref_p = None
        self.ref_psi = 0.0
        self.integ = np.zeros(7)
        self.closure = 0.0
        self.psi = 0.0
        self.bad_psi = []
        self.bad_place = []
        self.astray = 0
        self.shape = PRESHAPE
        self.t_plan = 0.0

        # keep the elbow away from the torso: tighter shoulder-roll limit
        self.lo = np.array(robot.arm_lower, float)
        self.hi = np.array(robot.arm_upper, float)
        self.hi[1] = -0.05
        # geom bookkeeping for collision checks
        self.arm_geom = set()
        self.other_geom = {}
        self.block_qadr = {}
        for c in COLORS:
            b = m.body("block_" + c)
            self.block_qadr[c] = int(m.jnt_qposadr[b.jntadr[0]])
        for i in range(m.ngeom):
            name = m.body(int(m.geom_bodyid[i])).name
            if name.startswith(("right_shoulder", "right_elbow", "right_wrist", "right_hand")):
                self.arm_geom.add(i)
            elif name.startswith("block_"):
                self.other_geom[i] = name[6:]
                m.geom_margin[i] = 0.007
            elif name.startswith("bin_"):
                self.other_geom[i] = "bin"
                m.geom_margin[i] = 0.007
            elif name == "table":
                self.other_geom[i] = "table"
            else:
                self.other_geom[i] = "body"
                m.geom_margin[i] = 0.008

    # ---------------- kinematics ----------------
    def ik(self, p, R, q0, iters=6, tol=False):
        m, d = self.m, self.d
        q = q0.copy()
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        lo, hi = self.lo, self.hi
        ep = er = np.zeros(3)
        for _ in range(iters):
            d.qpos[self.adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            cp = d.site_xpos[self.sid]
            cR = d.site_xmat[self.sid].reshape(3, 3)
            ep = p - cp
            er = 0.5 * (np.cross(cR[:, 0], R[:, 0]) + np.cross(cR[:, 1], R[:, 1])
                        + np.cross(cR[:, 2], R[:, 2]))
            if tol and np.linalg.norm(ep) < 1.5e-3 and np.linalg.norm(er) < 0.02:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            W = 0.25
            J = np.vstack([jp[:, self.dadr], W * jr[:, self.dadr]])
            e = np.concatenate([ep, W * er])
            A = J @ J.T + 1e-4 * np.eye(6)
            dq = J.T @ np.linalg.solve(A, e)
            null = 0.03 * (self.robot.home_arm - q)
            dq += null - J.T @ np.linalg.solve(A, J @ null)
            stuck = ((q <= lo + 1e-6) & (dq < 0)) | ((q >= hi - 1e-6) & (dq > 0))
            if stuck.any():
                J = J * (~stuck)
                A = J @ J.T + 1e-4 * np.eye(6)
                dq = J.T @ np.linalg.solve(A, e)
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, lo, hi)
        self.ik_err = (float(np.linalg.norm(ep)), float(np.linalg.norm(er)))
        return q

    def collision_cost(self, q, closure, ignore, kin_qpos):
        """Penalty for the arm/hand touching anything at this posture."""
        m, d = self.m, self.d
        d.qpos[:] = kin_qpos
        for c in COLORS:
            a = self.block_qadr[c]
            d.qpos[a:a + 3] = self.blocks[c]["pos"]
            d.qpos[a + 3:a + 7] = self.blocks[c]["quat"]
        d.qpos[self.adr] = q
        d.qpos[self.hadr] = hand_q(closure)
        mujoco.mj_forward(m, d)
        worst = {}
        for k in range(d.ncon):
            con = d.contact[k]
            g1, g2 = int(con.geom[0]), int(con.geom[1])
            if g1 in self.arm_geom and g2 in self.other_geom:
                o = self.other_geom[g2]
            elif g2 in self.arm_geom and g1 in self.other_geom:
                o = self.other_geom[g1]
            else:
                continue
            if o in ignore:
                continue
            if o == "table":
                depth = -con.dist
            else:
                depth = con.includemargin - con.dist
            if o == self.target:
                depth = -con.dist
            if depth > 0.001:
                worst[o] = max(worst.get(o, 0.0), depth)
        return sum(1.5 + 250 * v for v in worst.values())

    def evaluate(self, way, psi, checks, kin_qpos):
        """Follow a straight path from the current pose through the waypoints
        with IK (the branch that would actually be tracked), then score it.
        checks: list of (waypoint index or -1 for mid-path, closure, ignore)."""
        q = self.q.copy()
        pos, yaw = self.ref_p.copy(), self.ref_psi
        sols = []
        q_mid = q
        for i, w in enumerate(way):
            n = 8 if i == 0 else 3
            for k in range(1, n + 1):
                f = k / n
                q = self.ik(pos + f * (w - pos), heading_R(yaw + f * (psi - yaw)), q,
                            iters=25 if k == n else 10, tol=True)
                if i == 0 and k == 5:
                    q_mid = q.copy()
            sols.append((q.copy(), self.ik_err))
            pos, yaw = w.copy(), psi
        ep, er = sols[-1][1]
        cost = 300 * max(ep - 0.003, 0) + 6 * max(er - 0.05, 0)
        ep0, er0 = sols[0][1]
        cost += 50 * max(ep0 - 0.02, 0) + max(er0 - 0.2, 0)
        for idx, closure, ignore in checks:
            qq = q_mid if idx < 0 else sols[idx][0]
            cost += self.collision_cost(qq, closure, ignore, kin_qpos)
            if cost > 20:
                break
        return cost

    # ---------------- planning ----------------
    def grasp_point(self, psi):
        t = self.blocks[self.target]["pos"]
        return (np.array([t[0], t[1], t[2] + self.dz]) + GRASP_OX * xhat(psi)
                + GRASP_OZ * zhat(psi))

    def plan_grasp(self, kin_qpos):
        self.dz = GRASP_DZ
        head = self.blocks[self.target]["head"]
        cands = []
        for k in range(-3, 4):
            for off in (0, -13, 13, -26, 26):
                off *= DEG
                psi = wrap(head + k * np.pi / 2) + off
                if -100 * DEG < psi < 105 * DEG:
                    for shape in (PRESHAPE, 0.36):
                        pref = 1.5 * abs(off) + 0.35 * abs(psi - 0.1)
                        pref += 0.15 if shape != PRESHAPE else 0.0
                        pref += sum(1.0 for b in self.bad_psi if abs(wrap(b - psi)) < 10 * DEG)
                        cands.append((pref, psi, shape))
        cands.sort()
        best = (1e18, 0.0, PRESHAPE)
        for pref, psi, shape in cands:
            if pref >= best[0]:
                break
            p = self.grasp_point(psi)
            above = np.array([p[0], p[1], TRAVEL_Z])
            mid = np.array([p[0], p[1], p[2] + 0.04])
            checks = [(2, shape, ()), (1, shape, ()), (0, shape, ()), (-1, shape, ()),
                      (2, 0.45, (self.target,))]
            cost = pref + self.evaluate([above, mid, p], psi, checks, kin_qpos)
            if cost < best[0]:
                best = (cost, psi, shape)
        self.psi, self.shape = best[1], best[2]
        self.dz = GRASP_DZ
        if best[0] > 3.0:
            # hemmed in (usually by a bin wall): also consider a higher grasp
            self.dz = 0.02
            for pref, psi, shape in cands:
                if pref + 0.5 >= best[0]:
                    break
                p = self.grasp_point(psi)
                above = np.array([p[0], p[1], TRAVEL_Z])
                mid = np.array([p[0], p[1], p[2] + 0.04])
                checks = [(2, shape, ()), (1, shape, ()), (2, 0.45, (self.target,))]
                cost = 0.5 + pref + self.evaluate([above, mid, p], psi, checks, kin_qpos)
                if cost < best[0]:
                    best = (cost, psi, shape, 0.02)
            self.psi, self.shape = best[1], best[2]
            self.dz = best[3] if len(best) > 3 else GRASP_DZ
        t = self.blocks[self.target]
        self.plan_pose = (t["pos"].copy(), t["head"])
        print("grasp plan psi=%.0f shape=%.2f cost=%.2f" % (self.psi / DEG, self.shape, best[0]))

    def plan_place(self, kin_qpos, site, psi_now):
        t = self.blocks[self.target]
        dst = self.blocks[self.dest]
        rel = t["pos"] - site
        r = np.array([rel @ xhat(psi_now), rel @ zhat(psi_now)])
        aligned = psi_now + (dst["head"] - t["head"])
        aligned = (aligned - psi_now + np.pi / 4) % (np.pi / 2) - np.pi / 4 + psi_now
        opts = [aligned + k * np.pi / 2 for k in (-2, -1, 0, 1, 2)]
        opts += [psi_now + a * DEG for a in (0, -30, 30, -60, 60)]
        cands = []
        for psi in opts:
            if -100 * DEG < psi < 105 * DEG:
                pref = 0.25 * abs(psi - psi_now) + 0.2 * abs(psi - 0.1)
                pref += sum(1.5 for b in self.bad_place if abs(wrap(b - psi)) < 15 * DEG)
                cands.append((pref, psi))
        cands.sort()
        best = (1e18, psi_now)
        for pref, psi in cands:
            if pref >= best[0]:
                break
            off = r[0] * xhat(psi) + r[1] * zhat(psi)
            p = np.array([dst["pos"][0] - off[0], dst["pos"][1] - off[1],
                          dst["pos"][2] + 2 * BH - rel[2]])
            up = np.array([p[0], p[1], TRAVEL_Z])
            ig = (self.target,)
            checks = [(1, 0.9, ig), (0, 0.9, ig), (-1, 0.9, ig), (1, 0.3, ig)]
            cost = pref + self.evaluate([up, p], psi, checks, kin_qpos)
            if cost < best[0]:
                best = (cost, psi)
        self.place_psi = best[1]
        print("place plan psi=%.0f cost=%.2f" % (self.place_psi / DEG, best[0]))

    # ---------------- helpers ----------------
    def sense(self, obs):
        for name, b in obs["blocks"].items():
            pos = np.array(b["pos"], float)
            old = self.blocks.get(name)
            if old is not None and np.linalg.norm(pos - old["pos"]) < 0.02:
                pos = 0.5 * old["pos"] + 0.5 * pos
            self.blocks[name] = {"pos": pos, "quat": np.array(b["quat"], float),
                                 "head": cube_heading(b["quat"])}

    def set_state(self, s, t):
        print("t=%.2f %s ref=%s psi=%.2f tgt=%s dst=%s" % (
            t, s, np.round(self.ref_p, 3), self.ref_psi,
            np.round(self.blocks[self.target]["pos"], 3), np.round(self.blocks[self.dest]["pos"], 3)))
        self.state = s
        self.t0 = t
        self.settled = 0

    def restart(self, t, kin_qpos):
        self.t_plan = t
        self.plan_grasp(kin_qpos)
        self.set_state("approach", t)

    def move_ref(self, goal_p, goal_psi, speed, site, yaw_speed=2.0):
        dp = goal_p - self.ref_p
        n = np.linalg.norm(dp)
        step = min(speed * self.dt, 0.15 * n + 0.004)
        if n > step:
            dp *= step / n
        new = self.ref_p + dp
        # anti wind-up: do not run far ahead of the measured hand
        lag = new - site
        ln = np.linalg.norm(lag)
        if ln > 0.045 and ln > np.linalg.norm(self.ref_p - site):
            new = self.ref_p
        self.ref_p = new
        dy = goal_psi - self.ref_psi
        self.ref_psi += np.clip(dy, -yaw_speed * self.dt, yaw_speed * self.dt)

    def arrived(self, goal_p, goal_psi, site, tol):
        if np.linalg.norm(goal_p - self.ref_p) > 0.003 or abs(goal_psi - self.ref_psi) > 0.03:
            return False
        return np.linalg.norm(site - goal_p) < tol

    def stacked(self):
        a = self.blocks[self.target]["pos"]
        b = self.blocks[self.dest]["pos"]
        return (np.linalg.norm(a[:2] - b[:2]) < 0.018 and abs(a[2] - b[2] - 2 * BH) < 0.009)

    # ---------------- main ----------------
    def act(self, obs):
        t = obs["t"]
        self.sense(obs)
        kin_qpos = np.array(obs["kin"].qpos, float)
        site = np.array(obs["grasp_site_pos"], float)
        smat = np.array(obs["grasp_site_mat"], float).reshape(3, 3)
        if self.state is None:
            self.q = np.array(obs["arm_target"], float)
            self.ref_p = site.copy()
            self.ref_psi = float(np.arctan2(smat[1, 0], smat[0, 0]))
            self.restart(t, kin_qpos)

        tgt = self.blocks[self.target]["pos"]
        dst = self.blocks[self.dest]["pos"]
        el = t - self.t0
        speed = 0.3
        goal = self.ref_p.copy()
        psi = self.ref_psi

        if self.state in ("approach", "descend"):
            p0, h0 = self.plan_pose
            dh = (self.blocks[self.target]["head"] - h0 + np.pi / 4) % (np.pi / 2) - np.pi / 4
            moved = np.linalg.norm(tgt - p0) > 0.025 or abs(dh) > 12 * DEG
            if moved and t - self.t_plan > 0.4:
                self.restart(t, kin_qpos)
                el = 0.0

        if self.state == "approach":
            self.closure += np.clip(self.shape - self.closure, -0.08, 0.08)
            psi = self.psi
            p = self.grasp_point(psi)
            goal = np.array([p[0], p[1], TRAVEL_Z])
            # first rise vertically if low and far from the goal
            if self.ref_p[2] < 0.885 and np.linalg.norm(goal[:2] - self.ref_p[:2]) > 0.02:
                goal = np.array([self.ref_p[0], self.ref_p[1], TRAVEL_Z])
            elif self.arrived(goal, psi, site, 0.012) or el > 3.0:
                self.set_state("descend", t)
        elif self.state == "descend":
            self.closure = self.shape
            psi = self.psi
            goal = self.grasp_point(psi)
            speed = 0.18
            if np.linalg.norm(goal[:2] - self.ref_p[:2]) > 0.02:
                goal[2] = TRAVEL_Z
            if self.arrived(goal, psi, site, 0.006) or (el > 2.0 and np.linalg.norm(site - goal) < 0.015):
                self.set_state("close", t)
                self.grasp_goal = goal.copy()
            elif (el > 2.5 and len(self.bad_psi) >= 2 and site[2] - goal[2] < 0.03
                    and np.linalg.norm(site[:2] - goal[:2]) < 0.015):
                # something keeps blocking the last bit (e.g. a bin wall): try closing
                self.set_state("close", t)
                self.grasp_goal = self.ref_p.copy()
            elif el > 2.5:
                self.bad_psi.append(self.psi)
                self.restart(t, kin_qpos)
        elif self.state == "close":
            goal = self.grasp_goal
            psi = self.psi
            speed = 0.05
            self.closure = min(1.0, self.closure + self.dt / 0.55)
            if el > 0.7:
                self.set_state("lift", t)
                self.lift_xy = self.ref_p[:2].copy()
        elif self.state == "lift":
            self.closure = 1.0
            psi = self.psi
            goal = np.array([self.lift_xy[0], self.lift_xy[1], TRAVEL_Z])
            speed = 0.22
            if self.arrived(goal, psi, site, 0.02) or el > 1.5:
                if np.linalg.norm(tgt - site) < 0.04:
                    self.plan_place(kin_qpos, site, self.ref_psi)
                    self.set_state("transport", t)
                else:
                    self.bad_psi.append(self.psi)
                    self.restart(t, kin_qpos)
        elif self.state in ("transport", "lower"):
            self.closure = 1.0
            psi = self.place_psi
            rel = tgt - site
            if np.linalg.norm(rel) > 0.055:
                self.bad_psi.append(self.psi)
                self.restart(t, kin_qpos)
            elif self.state == "transport":
                # offset of the held cube once the hand has turned to the place heading
                sx, sz = xhat(self.ref_psi), zhat(self.ref_psi)
                off = (rel @ sx) * xhat(psi) + (rel @ sz) * zhat(psi)
                goal = np.array([dst[0] - off[0], dst[1] - off[1], max(TRAVEL_Z, dst[2] + 0.11)])
                speed = 0.28
                near = np.linalg.norm(goal - self.ref_p) < 0.006 and abs(psi - self.ref_psi) < 0.04
                if (near and np.linalg.norm(site - goal) < 0.015) or el > 3.0:
                    self.set_state("lower", t)
            else:
                err = dst[:2] - tgt[:2]
                herr = np.linalg.norm(err)
                zerr = tgt[2] - (dst[2] + 2 * BH + 0.001)
                goal = self.ref_p.copy()
                goal[:2] += 0.25 * err
                if herr > 0.012 and zerr < 0.015:
                    goal[2] += 0.004
                else:
                    goal[2] -= 0.25 * zerr
                speed = 0.12
                done = zerr < 0.003 and herr < 0.012
                self.settled = self.settled + 1 if done else max(self.settled - 1, 0)
                if self.settled >= 3 or (el > 2.5 and zerr < 0.01 and herr < 0.015):
                    self.set_state("release", t)
                    self.release_p = self.ref_p.copy()
                elif el > 4.5:
                    # cannot line the cube up like this: try another heading
                    self.bad_place.append(self.place_psi)
                    self.plan_place(kin_qpos, site, self.ref_psi)
                    self.set_state("transport", t)
        elif self.state == "release":
            goal = self.release_p
            speed = 0.05
            # open only until the fingers clear the cube; open fully once raised
            self.closure = max(0.33, self.closure - self.dt / 0.6)
            if self.closure <= 0.33 and el > 0.5:
                self.set_state("retreat", t)
        elif self.state == "retreat":
            if site[2] > self.release_p[2] + 0.04 or el > 1.0:
                self.closure = max(0.0, self.closure - self.dt / 0.3)
            goal = self.release_p - 0.012 * xhat(self.ref_psi)
            if el > 0.24:
                goal = goal + np.array([0, 0, 0.09])
            speed = 0.14
            # success ends the episode within ~0.5 s of letting go, so still being
            # here much later means it did not count: pick the cube up again
            if (el > 1.6 and not self.stacked()) or el > 3.5:
                self.restart(t, kin_qpos)
                goal = self.ref_p.copy()

        if self.state == "recover":
            self.q = self.q + np.clip(self.robot.home_arm - self.q, -0.05, 0.05)
            self.ref_p = site.copy()
            self.ref_psi = float(np.arctan2(smat[1, 0], smat[0, 0]))
            if (site[2] > 0.95 and el > 0.3) or el > 1.5:
                self.q = np.array(obs["arm_target"], float)
                if self.closure > 0.9 and np.linalg.norm(tgt - site) < 0.05:
                    self.plan_place(kin_qpos, site, self.ref_psi)
                    self.set_state("transport", t)
                else:
                    self.closure = 0.0
                    self.restart(t, kin_qpos)
        else:
            self.move_ref(goal, psi, speed, site)
            self.q = self.ik(self.ref_p, heading_R(self.ref_psi), self.q)
            astray = np.linalg.norm(site - self.ref_p) > 0.04
            self.astray = self.astray + 1 if astray else 0
            if self.astray > 25:
                self.astray = 0
                if self.state in ("transport", "lower"):
                    self.bad_place.append(self.place_psi)
                else:
                    self.bad_psi.append(self.psi)
                self.set_state("recover", t)

        # integral correction of servo error while the reference is nearly still
        meas = np.array(obs["qpos"][:7], float)
        last = np.array(obs["arm_target"], float) - self.integ
        if np.abs(self.q - last).max() < 0.01:
            self.integ = np.clip(self.integ + 0.08 * (self.q - meas), -0.1, 0.1)
        action = self.q + self.integ
        return np.concatenate([action, [self.closure]])
