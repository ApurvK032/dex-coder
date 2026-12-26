
import numpy as np
import mujoco

DT = 0.04
GRASP_DZ = 0.006      # grasp site height above cube centre
GRASP_DX = -0.007     # site shift along closing axis (more thumb clearance)
PRE_Z = 0.10
LIFT_Z = 0.935
RELEASE_Z = 0.866


def rot_from(az, tilt, roll):
    """Top-down grasp frame: x = closing axis, y = out of palm (down)."""
    ca, sa, ct, st = np.cos(az), np.sin(az), np.cos(tilt), np.sin(tilt)
    x = np.array([ca * ct, sa * ct, -st])
    y = np.array([-ca * st, -sa * st, -ct])
    z = np.cross(x, y)
    c, s = np.cos(roll), np.sin(roll)
    return np.column_stack([x, c * y + s * z, -s * y + c * z])


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def exprot(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def smooth(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.adr = np.array(robot.arm_qpos_adr)
        self.dofs = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower) + 0.01
        self.hi = np.array(robot.arm_upper) - 0.01
        self.home = np.array(robot.home_arm, float)
        self.target = task["target"]
        self.dest = np.array(robot.bin_xy[task["destination"]], float)
        rng = np.random.default_rng(1)
        self.seeds = [self.home] + [rng.uniform(self.lo, self.hi) for _ in range(3)]

        m = self.m
        self.block_qadr = {}
        self.block_geom = {}
        for c in ("red", "green", "blue"):
            b = m.body("block_" + c).id
            self.block_qadr[c] = m.jnt_qposadr[m.body_jntadr[b]]
            self.block_geom[c] = m.geom("block_" + c).id
        self.hand_geoms = []
        self.obstacles = []
        for g in range(m.ngeom):
            body = m.body(m.geom_bodyid[g]).name
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if body.startswith("right_hand") or body.startswith("right_wrist") or body == "right_elbow_link":
                self.hand_geoms.append(g)
            if body.startswith("bin_"):
                self.obstacles.append(g)
        # parts of the robot itself the moving arm must not run into
        self.self_obst = [g for g in range(m.ngeom)
                          if (m.geom_contype[g] or m.geom_conaffinity[g])
                          and m.body(m.geom_bodyid[g]).name in
                          ("torso_link", "pelvis", "waist_yaw_link", "right_hip_pitch_link",
                           "right_hip_roll_link")]

        self.arm_geoms = self.hand_geoms + [
            g for g in range(m.ngeom)
            if (m.geom_contype[g] or m.geom_conaffinity[g])
            and m.body(m.geom_bodyid[g]).name == "right_shoulder_yaw_link"]

        self.phase = "init"
        self.pt = 0.0
        self.qcmd = self.home.copy()
        self.closure = 0.0
        self.corr = np.zeros(7)
        self.est = {}
        self.plan = None
        self.tries = 0
        self.failed = []

    # ---------------- kinematics ----------------
    def fk(self, q):
        self.d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid], self.d.site_xmat[self.sid].reshape(3, 3)

    def ik(self, pos, R, q0, iters=60):
        q = np.clip(q0, self.lo, self.hi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, M = self.fk(q)
            ep = pos - p
            er = 0.5 * (np.cross(M[:, 0], R[:, 0]) + np.cross(M[:, 1], R[:, 1])
                        + np.cross(M[:, 2], R[:, 2]))
            if ep @ ep < 2.5e-7 and er @ er < 2.5e-5:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dofs], 0.25 * jr[:, self.dofs]])
            e = np.r_[ep, 0.25 * er]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            n = np.linalg.norm(dq)
            if n > 0.3:
                dq *= 0.3 / n
            q = np.clip(q + dq, self.lo, self.hi)
        p, M = self.fk(q)
        ep = np.linalg.norm(pos - p)
        er = np.linalg.norm(rotvec(R @ M.T))
        return q, ep, er

    def clearance(self, q, geoms, maxd=0.03):
        """Smallest distance between the hand and the given geoms at arm pose q."""
        self.d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        best = maxd
        ft = np.zeros(6)
        for o in geoms:
            op = self.d.geom_xpos[o]
            for g in self.hand_geoms:
                if np.linalg.norm(self.d.geom_xpos[g] - op) > self.m.geom_rbound[g] + self.m.geom_rbound[o] + maxd:
                    continue
                dist = mujoco.mj_geomDistance(self.m, self.d, g, o, maxd, ft)
                best = min(best, dist)
        return best

    def self_clearance(self, q):
        """Distance between the moving arm and the rest of the robot."""
        keep = self.hand_geoms
        self.hand_geoms = self.arm_geoms
        d = self.clearance(q, self.self_obst, 0.02)
        self.hand_geoms = keep
        return d

    # ---------------- perception ----------------
    def cube_yaw(self, quat):
        M = np.zeros(9)
        mujoco.mju_quat2Mat(M, np.array(quat, float))
        M = M.reshape(3, 3)
        k = int(np.argmin(np.abs(M[2, :])))
        a = M[:, k]
        return np.arctan2(a[1], a[0])

    def update_estimates(self, obs):
        for c, b in obs["blocks"].items():
            p = np.array(b["pos"], float)
            yaw = self.cube_yaw(b["quat"])
            v = np.array([np.cos(4 * yaw), np.sin(4 * yaw)])
            if c not in self.est or np.linalg.norm(p - self.est[c][0]) > 0.015:
                self.est[c] = [p, v]
            else:
                e = self.est[c]
                e[0] = e[0] + 0.35 * (p - e[0])
                e[1] = e[1] + 0.35 * (v - e[1])

    def yaw_of(self, c):
        v = self.est[c][1]
        return np.arctan2(v[1], v[0]) / 4

    # ---------------- planning ----------------
    def grasp_points(self, cube, R):
        g = cube + GRASP_DX * R[:, 0]
        g[2] = max(cube[2] + GRASP_DZ, self.r.table_height + 0.029)
        pre = g + np.array([0, 0, PRE_Z])
        return pre, g

    def set_hand(self, c):
        a = min(c / 0.5, 1.0)
        b = max(c - 0.5, 0.0) / 0.5
        self.d.qpos[self.r.hand_qpos_adr] = [0, 0.25 - 0.75 * b, -0.4 * b,
                                             1.5 * a, 0.4 * a, 1.5 * a, 0.4 * a]

    def make_plan(self):
        cube = self.est[self.target][0].copy()
        yaw = self.yaw_of(self.target)
        others = [c for c in self.est if c != self.target]
        for c in ("red", "green", "blue"):
            a = self.block_qadr[c]
            self.d.qpos[a:a + 3] = self.est[c][0]
            y = self.yaw_of(c)
            self.d.qpos[a + 3:a + 7] = [np.cos(y / 2), 0, 0, np.sin(y / 2)]
        self.set_hand(0.0)
        obst = [self.block_geom[c] for c in others] + self.obstacles

        cands = []
        for k in range(-4, 5):
            az = yaw + k * np.pi / 2
            if abs(az) > 2.0:
                continue
            for roll in (0.0, 0.3, -0.3, 0.6, -0.6):
                for tilt in (0.0, 0.22):
                    R = rot_from(az, tilt, roll)
                    prior = 0.25 * abs(roll) + 0.2 * abs(tilt) + 0.08 * abs(az)
                    cands.append((prior, az, roll, tilt, R))
        cands.sort(key=lambda c: c[0])
        best = None
        for prior, az, roll, tilt, R in cands:
            if best is not None and prior >= best[0]:
                break
            pre, g = self.grasp_points(cube, R)
            qpre = None
            for s in self.seeds:
                q, ep, er = self.ik(pre, R, s)
                if ep < 0.004 and er < 0.04:
                    qpre = q
                    break
            if qpre is None:
                continue
            q = qpre
            cost = prior
            mid = (pre + g) / 2
            q, ep, er = self.ik(mid, R, q, 25)
            qmid = q
            qg, ep2, er2 = self.ik(g, R, q, 25)
            ql, ep3, er3 = self.ik(np.array([g[0], g[1], LIFT_Z]), R, qg, 40)
            cost += 300 * (ep + ep2 + 0.3 * ep3) + 4 * (er + er2 + 0.3 * er3)
            if best is not None and cost >= best[0]:
                continue
            cl = min(self.clearance(qg, obst), self.clearance(qmid, obst))
            cost += 150 * max(0, 0.015 - cl)
            # fingers sweep an arc while closing: keep it away from bins and cubes
            sweep = 0.03
            for c in (0.1, 0.2, 0.3, 0.4, 0.5):
                self.set_hand(c)
                sweep = min(sweep, self.clearance(qg, obst))
            self.set_hand(0.0)
            cost += 200 * max(0, 0.012 - sweep)
            for fR in self.failed:
                if np.linalg.norm(rotvec(R @ fR.T)) < 0.5:
                    cost += 0.5
            path = min(self.clearance(self.home + s * (qpre - self.home), obst, 0.02)
                       for s in (0.6, 0.75, 0.9, 1.0))
            cost += 60 * max(0, 0.012 - path)
            body = min(self.self_clearance(x) for x in
                       (qpre, qg, ql, 0.5 * (self.home + qpre)))
            cost += 150 * max(0, 0.008 - body)
            if best is None or cost < best[0]:
                best = (cost, R, qpre, qg)
                self.dbg = (round(az, 2), roll, tilt, round(cost, 2), round(cl, 3), round(sweep, 3), round(path, 3))
        if best is None:
            # fall back to the least-bad pose
            R = rot_from(0.0, 0.0, 0.0)
            pre, g = self.grasp_points(cube, R)
            qpre = min((self.ik(pre, R, s) for s in self.seeds), key=lambda a: a[1] + 0.05 * a[2])[0]
            best = (99, R, qpre, qpre)
        print("plan az,roll,tilt,cost,cl,sweep,path", getattr(self, "dbg", None))
        return {"R": best[1], "qpre": best[2], "cube": cube, "cost": best[0]}

    def plan_transport(self, q0, R0):
        """Pick an arm pose above the bin (and check the release pose) that the arm
        can reach accurately, preferring little rotation of the held cube."""
        above = np.array([self.dest[0], self.dest[1], LIFT_Z])
        cands = []
        for az in (-1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2):
            for roll in (0.0, 0.3, -0.3, 0.6, -0.6):
                for tilt in (0.0, 0.22):
                    cands.append(rot_from(az, tilt, roll))
        cands.sort(key=lambda R: np.linalg.norm(rotvec(R @ R0.T)))
        cands.insert(0, R0)
        best = None
        for R1 in cands:
            prior = 0.1 * np.linalg.norm(rotvec(R1 @ R0.T))
            if best is not None and prior >= best[0]:
                continue
            for s in [q0] + self.seeds[:3]:
                qa, ep, er = self.ik(above, R1, s, 60)
                if ep < 0.004 and er < 0.04:
                    break
            else:
                continue
            cost = prior + 0.05 * np.max(np.abs(qa - q0))
            # release pose, including some room for closed-loop corrections
            qr, ep, er = self.ik(np.array([above[0], above[1], RELEASE_Z]), R1, qa, 40)
            worst = ep + 0.05 * er
            for dx, dy in ((0.02, 0.02), (-0.02, -0.02), (0.02, -0.02), (-0.02, 0.02)):
                _, ep, er = self.ik(np.array([above[0] + dx, above[1] + dy, RELEASE_Z]), R1, qr, 25)
                worst = max(worst, 0.5 * (ep + 0.05 * er))
            cost += 100 * max(0.0, worst - 0.002)
            zmin = min(self.fk(q0 + u * (qa - q0))[0][2] for u in (0.2, 0.4, 0.6, 0.8))
            cost += 30 * max(0.0, 0.915 - zmin)
            body = min(self.self_clearance(x) for x in (qa, qr, 0.5 * (q0 + qa)))
            cost += 150 * max(0.0, 0.008 - body)
            if best is None or cost < best[0]:
                best = (cost, R1, qa)
        if best is None:
            best = (99, R0, self.ik(above, R0, q0, 100)[0])
        print("transport plan cost %.3f" % best[0])
        return best[1], best[2]

    # ---------------- motion helpers ----------------
    def start_joint(self, phase, qgoal, speed):
        self.jseg = (self.qcmd.copy(), qgoal.copy(),
                     max(0.8, 1.5 * np.max(np.abs(qgoal - self.qcmd)) / speed))
        self.start(phase)

    def joint_step(self):
        q0, q1, dur = self.jseg
        self.qcmd = q0 + smooth(self.pt / dur) * (q1 - q0)
        return self.pt >= dur

    def start(self, phase):
        self.phase = phase
        self.pt = 0.0

    def start_cart(self, phase, pos, R, dur):
        """Begin a straight-line move from the current commanded pose."""
        p, M = self.fk(self.qcmd)
        self.seg = (p.copy(), M.copy(), np.array(pos, float), R, dur)
        self.start(phase)

    def cart_step(self, end=None):
        p0, R0, p1, R1, dur = self.seg
        if end is not None:
            p1 = end
        s = smooth(self.pt / dur)
        w = rotvec(R1 @ R0.T)
        self.qcmd = self.ik(p0 + s * (p1 - p0), exprot(s * w) @ R0, self.qcmd, 20)[0]
        return self.pt >= dur

    def start_approach(self):
        self.tries += 1
        self.plan = self.make_plan()
        self.q0 = self.qcmd.copy()
        dq = np.max(np.abs(self.plan["qpre"] - self.q0))
        self.dur = max(1.0, 1.5 * dq / 1.5)
        self.start("approach")

    def holding(self, obs):
        b = np.array(obs["blocks"][self.target]["pos"])
        return np.linalg.norm(b - obs["grasp_site_pos"]) < 0.055

    def abort(self, why):
        print("abort", why, "t=%.2f" % self.t)
        p, M = self.fk(self.qcmd)
        up = p.copy()
        up[2] = max(p[2] + 0.04, 0.93)
        self.start_cart("recover", up, M.copy(), 0.6)

    def in_bin(self, p):
        h = self.r.bin_inner_half_size
        return (abs(p[0] - self.dest[0]) < h and abs(p[1] - self.dest[1]) < h
                and p[2] < self.r.table_height + 0.06)

    # ---------------- main ----------------
    def act(self, obs):
        self.t = obs["t"]
        self.update_estimates(obs)
        q = np.array(obs["qpos"][:7])
        site = np.array(obs["grasp_site_pos"])
        cube = self.est[self.target][0]
        ph = self.phase

        if ph == "init":
            self.qcmd = np.array(obs["arm_target"], float)
            self.start_approach()
            ph = self.phase
        self.pt += DT

        if ph == "approach":
            s = smooth(self.pt / self.dur)
            self.qcmd = self.q0 + s * (self.plan["qpre"] - self.q0)
            self.closure = max(0.0, self.closure - 0.1)
            moved = np.linalg.norm(cube - self.plan["cube"]) > 0.03
            if moved and self.tries < 8:
                self.start_approach()
            elif self.pt >= self.dur + 0.15:
                R = self.plan["R"]
                _, g = self.grasp_points(cube.copy(), R)
                self.start_cart("descend", g, R, 1.1)

        elif ph == "descend":
            R = self.plan["R"]
            _, g = self.grasp_points(cube.copy(), R)
            if np.linalg.norm(cube - self.plan["cube"]) > 0.04:
                self.abort("cube moved while descending")
            else:
                done = self.cart_step(g)
                if done and (np.linalg.norm(site - g) < 0.006 or self.pt > 1.9):
                    self.grasp_pos = g.copy()
                    self.start("close")

        elif ph == "close":
            self.closure = min(1.0, self.pt / 0.8)
            self.qcmd = self.ik(self.grasp_pos, self.plan["R"], self.qcmd, 10)[0]
            if self.pt >= 1.2:
                up = self.grasp_pos.copy()
                up[2] = LIFT_Z
                self.start_cart("lift", up, self.plan["R"], 0.9)

        elif ph == "lift":
            self.closure = 1.0
            done = self.cart_step()
            if done and self.pt > 1.05:
                if not self.holding(obs) or cube[2] < 0.86:
                    self.failed.append(self.plan["R"])
                    self.abort("grasp failed")
                else:
                    M = self.fk(self.qcmd)[1].copy()
                    self.binR, self.q_above = self.plan_transport(self.qcmd, M)
                    self.start_joint("transport", self.q_above, 1.0)

        elif ph == "transport":
            self.closure = 1.0
            done = self.joint_step()
            if not self.holding(obs):
                self.abort("lost cube in transport")
            elif done and self.pt > self.jseg[2] + 0.2:
                off = np.clip(cube[:2] - site[:2], -0.025, 0.025)
                self.drop = np.array([self.dest[0] - off[0], self.dest[1] - off[1], RELEASE_Z])
                self.start_cart("lower", self.drop, self.binR, 0.9)

        elif ph == "lower":
            self.closure = 1.0
            # closed loop on the cube itself: covers grasp offset and arm errors
            err = self.dest - cube[:2]
            if self.pt > 0.4:
                self.drop[:2] += 0.1 * np.clip(err, -0.03, 0.03)
                self.drop[:2] = np.clip(self.drop[:2], self.dest - 0.05, self.dest + 0.05)
            done = self.cart_step(self.drop)
            if not self.holding(obs):
                self.abort("lost cube while lowering")
            elif done and ((self.pt > 1.2 and np.linalg.norm(err) < 0.015 and cube[2] < 0.875)
                           or self.pt > 2.5):
                self.start("open")

        elif ph == "open":
            self.closure = max(0.0, 1.0 - self.pt / 0.6)
            if self.pt >= 0.9:
                self.start_joint("retreat", self.q_above, 1.0)

        elif ph == "retreat":
            self.closure = 0.0
            done = self.joint_step()
            if done and self.pt > self.jseg[2] + 0.4:
                self.start("done")

        elif ph == "done":
            self.closure = 0.0
            still = np.linalg.norm(obs["blocks"][self.target]["linvel"]) < 0.03
            if self.pt > 0.8 and still and not self.in_bin(cube) and self.tries < 6 and cube[2] > 0.77:
                self.start_approach()

        elif ph == "recover":
            self.closure = max(0.0, self.closure - 0.08)
            done = self.cart_step()
            if done and self.pt > 1.0:
                if cube[2] > 0.77 and not self.in_bin(cube):
                    self.start_approach()
                else:
                    self.start("done")

        # integral correction of joint tracking error when moving slowly
        if self.pt > 0 and hasattr(self, "prev"):
            if np.max(np.abs(self.qcmd - self.prev)) < 0.012:
                err = self.prev - q
                self.corr = np.clip(self.corr + 0.06 * np.clip(err, -0.05, 0.05), -0.08, 0.08)
            else:
                self.corr *= 0.98
        self.prev = self.qcmd.copy()
        return np.r_[self.qcmd + self.corr, self.closure]
