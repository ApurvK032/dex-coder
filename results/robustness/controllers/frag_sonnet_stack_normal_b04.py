import numpy as np
import mujoco

UP = np.array([0.0, 0.0, 1.0])
# preferred arm postures for the redundant degree of freedom (second: elbow out)
RESTS = (np.array([0.4, -0.3, -0.2, -0.2, -0.9, 0.0, 0.3]),
         np.array([0.4, -0.8, -0.2, -0.2, -0.9, 0.0, 0.3]))


def quat2mat(q):
    R = np.zeros(9)
    q = np.asarray(q, float)
    mujoco.mju_quat2Mat(R, q / np.linalg.norm(q))
    return R.reshape(3, 3)


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def expmap(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def hand_frame(psi):
    """Top-down grasp frame: x (fingers) horizontal at angle psi, y down."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = -UP
    return np.column_stack([x, y, np.cross(x, y)])


class Controller:
    PSI_PREF = 0.2
    OFF_UP = 0.004  # grasp site above the cube centre
    OFF_X = -0.014  # grasp site shift from the cube centre along the fingers
    CLOSE_RATE = 0.045  # closure per step while grasping
    # (dx, dz) changes to the grasp point on successive retries
    VARY = ((0.0, 0.0), (0.008, 0.0), (-0.004, 0.006), (0.014, 0.004), (-0.004, -0.004))
    MARGIN = 0.006  # clearance kept from other cubes when choosing a grasp

    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.qadr = np.array(robot.arm_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower) + 0.02
        self.hi = np.array(robot.arm_upper) - 0.02
        self.rest = RESTS[0]
        self.dt = robot.control_dt
        self.table = robot.table_height
        self.h = robot.block_half_size
        self.q_cmd = None
        self.p_cmd = None
        self.R_cmd = None
        self.closure = 0.0
        self.phase = "start"
        self.pt = 0.0  # time in phase
        self.ierr = np.zeros(3)
        self.blocks = {}
        self.attempt = 0
        self.psi = 0.0
        self.psi_place = 0.0
        self.path = None
        self.rising = False
        self.hand_points = self.sample_hand(robot)
        # geoms used for the self-collision check (my private model copy)
        self.arm_geoms, self.body_geoms = set(), set()
        for i in range(self.m.ngeom):
            name = self.m.body(int(self.m.geom_bodyid[i])).name
            if any(s in name for s in ("right_elbow", "right_wrist", "right_hand", "right_shoulder_yaw")):
                self.arm_geoms.add(i)
            elif not any(s in name for s in ("right_", "block", "bin", "table", "world")):
                self.body_geoms.add(i)

    # ------------------------------------------------------- collision check
    def sample_hand(self, robot):
        """Surface points of the hand in the grasp frame, per closure value."""
        m, d = self.m, mujoco.MjData(self.m)
        d.qpos[:] = m.qpos0
        out = {}
        hadr = np.array(robot.hand_qpos_adr)
        for c in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            f, g = min(c, 0.5), max(c - 0.5, 0.0)
            d.qpos[hadr] = [0, 0.25 - 1.5 * g, -0.8 * g, 3 * f, 0.8 * f, 3 * f, 0.8 * f]
            mujoco.mj_kinematics(m, d)
            S = d.site_xpos[self.sid]
            R = d.site_xmat[self.sid].reshape(3, 3)
            pts = []
            for i in range(m.ngeom):
                name = m.body(int(m.geom_bodyid[i])).name
                if not ("right_hand" in name or "right_wrist" in name) or not m.geom_contype[i]:
                    continue
                if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = m.geom_dataid[i]
                    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                    v = m.mesh_vert[a:a + n:max(1, n // 60)]
                else:
                    s = m.geom_size[i]
                    v = np.array([[a * s[0], b * s[1], e * s[2]]
                                  for a in (-1, 0, 1) for b in (-1, 0, 1) for e in (-1, 0, 1)])
                w = d.geom_xpos[i] + v @ d.geom_xmat[i].reshape(3, 3).T
                pts.append((w - S) @ R)
            out[c] = np.vstack(pts)
        return out

    def obstacles(self, exclude):
        obs = []
        for c, b in self.blocks.items():
            if c not in exclude:
                obs.append((b["pos"], b["R"], np.full(3, self.h + self.MARGIN)))
        outer = self.r.bin_inner_half_size + self.r.bin_wall_thickness + 0.006
        hz = self.r.bin_wall_height / 2 + 0.004
        for xy in self.r.bin_xy.values():
            obs.append((np.array([xy[0], xy[1], self.table + hz]), np.eye(3), np.array([outer, outer, hz])))
        return obs

    def collisions(self, site, R, closures, obstacles):
        n = 0
        for c in closures:
            w = site + self.hand_points[c] @ R.T
            for pos, Ro, half in obstacles:
                n += int(np.sum(np.all(np.abs((w - pos) @ Ro) < half, axis=1)))
        return n

    def self_collides(self, q):
        self.fk(q)
        margin = self.m.geom_margin.copy()
        for i in self.arm_geoms:
            self.m.geom_margin[i] = 0.008
        mujoco.mj_collision(self.m, self.d)
        self.m.geom_margin[:] = margin
        for k in range(self.d.ncon):
            c = self.d.contact[k]
            a, b = int(c.geom1), int(c.geom2)
            if (a in self.arm_geoms and b in self.body_geoms) or (b in self.arm_geoms and a in self.body_geoms):
                return True
        return False

    # ------------------------------------------------------------------ IK
    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=8, rest=None):
        rest = self.rest if rest is None else rest
        q = q0.copy()
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        W = 0.3  # weight of orientation error vs position (m/rad)
        for _ in range(iters):
            pc, Rc = self.fk(q)
            ep = p - pc
            er = rotvec(R @ Rc.T)
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dadr], W * jr[:, self.dadr]])
            e = np.concatenate([ep, W * er])
            A = J @ J.T + 1e-4 * np.eye(6)
            dq = J.T @ np.linalg.solve(A, e)
            N = np.eye(7) - J.T @ np.linalg.solve(A, J)
            dq += N @ (0.05 * (rest - q))
            n = np.max(np.abs(dq))
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q

    def ik_quality(self, poses):
        """Best of the rest postures for reaching the poses in turn.

        Returns (cost, joint solution of the first pose, rest posture)."""
        best = None
        for j, rest in enumerate(RESTS):
            q = rest.copy()
            first = None
            cost = 0.3 * j
            for i, (p, R) in enumerate(poses):
                q = self.ik(p, R, q, iters=50 if i == 0 else 30, rest=rest)
                pc, Rc = self.fk(q)
                cost += np.linalg.norm(p - pc) * 100 + np.linalg.norm(rotvec(R @ Rc.T)) * 4
                if self.self_collides(q):
                    cost += 3.0
                if first is None:
                    first = q.copy()
            if best is None or cost < best[0]:
                best = (cost, first, rest)
            if cost < 0.5:
                break
        return best

    # ------------------------------------------------------------ helpers
    def set_phase(self, name):
        self.phase = name
        self.pt = 0.0
        self.path = None

    def cube(self, c):
        return self.blocks[c]["pos"]

    def update_blocks(self, obs):
        for c, b in obs["blocks"].items():
            pos = np.array(b["pos"], float)
            R = quat2mat(b["quat"])
            old = self.blocks.get(c)
            if old is None or np.linalg.norm(pos - old["pos"]) > 0.012:
                p = pos
            else:
                # average out sensor noise on cubes at rest; follow the carried one closely
                held = c == self.task["target"] and self.phase in ("lift", "carry", "lower")
                a = 0.5 if held else 0.2
                p = (1 - a) * old["pos"] + a * pos
            self.blocks[c] = {"pos": p, "R": R}

    def cube_yaw(self, c):
        R = self.blocks[c]["R"]
        k = int(np.argmax(np.abs(R[2, :])))
        a = R[:, (k + 1) % 3]  # a horizontal face normal
        return np.arctan2(a[1], a[0])

    def grasp_point(self, p, R):
        dx, dz = self.VARY[self.attempt % len(self.VARY)]
        return p + R[:, 0] * (self.OFF_X + dx) + UP * (self.OFF_UP + dz)

    def plan_grasp(self):
        """Choose the grasp heading among the four face-aligned ones."""
        tgt = self.task["target"]
        p = self.cube(tgt)
        yaw = self.cube_yaw(tgt)
        obstacles = self.obstacles((tgt,))
        best = None
        for k in range(-4, 5):
            psi = yaw + k * np.pi / 2
            if not -1.6 < psi < 1.7:
                continue
            R = hand_frame(psi)
            gp = self.grasp_point(p, R)
            cost, q, rest = self.ik_quality([(gp + UP * 0.09, R), (gp, R), (gp + UP * 0.11, R)])
            cost += 0.8 * abs(psi - self.PSI_PREF)
            n = (self.collisions(gp, R, self.hand_points.keys(), obstacles)
                 + self.collisions(gp + UP * 0.045, R, (0.0,), obstacles)
                 + self.collisions(gp + UP * 0.09, R, (0.0,), obstacles))
            if n:
                cost += 2.0 + 0.03 * min(n, 100)
            # prefer a different grasp after failures
            if self.attempt >= 2:
                cost += 0.7 * ((k + self.attempt) % 2)
            if best is None or cost < best[0]:
                best = (cost, psi, q, rest)
        _, self.psi, self.q_goal, self.rest = best

    def plan_place(self, sR, sp, tp, dp):
        """Choose the hand heading used to set the cube down."""
        tgt = self.task["target"]
        rel = sR.T @ (tp - sp)
        top = dp + UP * (2 * self.h)
        obstacles = self.obstacles((tgt, self.task["destination"]))
        cur = np.arctan2(sR[1, 0], sR[0, 0])
        best = None
        for deg in (-60, -30, -15, 0, 15, 30, 45, 60, 80):
            psi = np.radians(deg)
            R = hand_frame(psi)
            site = top - R @ rel
            cost, q, rest = self.ik_quality([(site + UP * 0.045, R), (site, R), (site + UP * 0.1, R)])
            cost += 0.4 * abs(psi - cur) + 0.2 * abs(psi - self.PSI_PREF)
            n = (self.collisions(site, R, (0.0, 0.2, 0.4), obstacles)
                 + self.collisions(site + UP * 0.05, R, (0.0, 0.5), obstacles))
            if n:
                cost += 2.0 + 0.03 * min(n, 100)
            if best is None or cost < best[0]:
                best = (cost, psi, q, rest)
        _, self.psi_place, self.q_goal, self.rest = best

    def move(self, p_goal, R_goal, v=0.4, w=2.0):
        """Advance the Cartesian command towards a goal pose."""
        d = p_goal - self.p_cmd
        n = np.linalg.norm(d)
        step = min(v * self.dt, 0.25 * n + 0.002)
        self.p_cmd = p_goal.copy() if n <= step else self.p_cmd + d * step / n
        r = rotvec(R_goal @ self.R_cmd.T)
        a = np.linalg.norm(r)
        s = w * self.dt
        self.R_cmd = R_goal.copy() if a <= s else expmap(r * s / a) @ self.R_cmd

    def follow(self, p_goal, R_goal, speed):
        """Large motion: the site goes in a straight line while the arm posture
        is guided along the joint-space line to a known good solution."""
        if self.path is None:
            p0, R0 = self.fk(self.q_cmd)
            T = max(np.linalg.norm(p_goal - p0) / speed,
                    np.max(np.abs(self.q_goal - self.q_cmd)) / 1.3, 0.3)
            self.path = {"p0": p0, "R0": R0, "q0": self.q_cmd.copy(), "T": 1.25 * T, "t": 0.0}
        path = self.path
        path["t"] += self.dt
        u = min(1.0, path["t"] / path["T"])
        s = 0.5 * u + 0.5 * u * u * (3 - 2 * u)
        self.q_goal = self.ik(p_goal, R_goal, self.q_goal, iters=3)
        ref = path["q0"] + s * (self.q_goal - path["q0"])
        p = path["p0"] + s * (p_goal - path["p0"])
        R = expmap(s * rotvec(R_goal @ path["R0"].T)) @ path["R0"]
        q = self.ik(p, R, ref, iters=5, rest=ref)
        self.q_cmd = self.q_cmd + np.clip(q - self.q_cmd, -0.08, 0.08)
        self.p_cmd, self.R_cmd = self.fk(self.q_cmd)
        return u >= 1.0

    def is_on(self):
        t = self.blocks[self.task["target"]]
        d = self.blocks[self.task["destination"]]
        rel = t["pos"] - d["pos"]
        return np.linalg.norm(rel[:2]) < 0.018 and abs(rel[2] - 2 * self.h) < 0.009

    def retry(self):
        self.attempt += 1
        print("retry", self.attempt, "from", self.phase,
              {c: np.round(b["pos"], 3).tolist() for c, b in self.blocks.items()})
        self.closure = 0.0
        self.plan_grasp()
        self.rising = True
        self.ierr[:] = 0
        self.set_phase("approach")

    # ---------------------------------------------------------------- act
    def act(self, obs):
        self.d.qpos[:] = obs["kin"].qpos
        self.update_blocks(obs)
        sp = np.array(obs["grasp_site_pos"], float)
        sR = np.array(obs["grasp_site_mat"], float).reshape(3, 3)
        if self.q_cmd is None:
            self.q_cmd = np.array(obs["arm_target"], float)
            self.p_cmd, self.R_cmd = self.fk(self.q_cmd)
        self.pt += self.dt
        tgt, dst = self.task["target"], self.task["destination"]
        tp = self.cube(tgt)
        dp = self.cube(dst)
        cartesian = True  # whether p_cmd / R_cmd still need to be turned into joints

        if self.phase == "start":
            self.plan_grasp()
            self.set_phase("approach")

        if self.phase == "approach":
            R = hand_frame(self.psi)
            gp = self.grasp_point(tp, R)
            pre = gp + UP * 0.09
            self.closure = max(0.0, self.closure - 0.1)
            # after a failure, rise first so that nothing gets swept over
            if self.rising and sp[2] < self.table + 0.12 and self.pt < 1.2:
                self.move(np.array([self.p_cmd[0], self.p_cmd[1], self.table + 0.16]), self.R_cmd.copy(), v=0.3)
            else:
                if self.rising:
                    self.rising = False
                    self.pt = 0.0
                cartesian = False
                done = self.follow(pre + self.ierr, R, speed=0.4)
                close = np.linalg.norm(sp - pre) < 0.015 and np.linalg.norm(rotvec(R @ sR.T)) < 0.09
                if done and (close or self.pt > self.path["T"] + 0.8):
                    self.set_phase("descend")

        elif self.phase == "descend":
            R = hand_frame(self.psi)
            gp = self.grasp_point(tp, R)
            lateral = np.linalg.norm((sp - gp)[:2])
            goal = gp.copy()
            if lateral > 0.012:
                goal[2] = max(gp[2], min(sp[2], gp[2] + 0.09))
            self.move(goal, R, v=0.25)
            if (np.linalg.norm(sp - gp) < 0.008 and self.pt > 0.2) or self.pt > 2.0:
                self.set_phase("close")

        elif self.phase == "close":
            self.closure = min(1.0, self.closure + self.CLOSE_RATE)
            if self.closure >= 1.0 and self.pt > self.dt / self.CLOSE_RATE + 0.12:
                self.lift_goal = self.p_cmd.copy()
                self.lift_goal[2] = self.table + 0.145
                self.set_phase("lift")

        elif self.phase == "lift":
            self.closure = 1.0
            self.move(self.lift_goal, self.R_cmd.copy(), v=0.3)
            if sp[2] > self.lift_goal[2] - 0.012 or self.pt > 1.5:
                if tp[2] > self.table + 0.07 and np.linalg.norm(tp - sp) < 0.07:
                    self.plan_place(sR, sp, tp, dp)
                    self.set_phase("carry")
                else:
                    self.retry()

        elif self.phase in ("carry", "lower"):
            self.closure = 1.0
            if np.linalg.norm(tp - sp) > 0.075:
                self.retry()
            else:
                cartesian = self.phase == "lower"
                self.place_step(sp, sR, tp, dp)

        elif self.phase == "release":
            # open quickly enough that thumb and fingers part together
            if self.pt <= 0.13:
                self.closure = 0.45
            elif self.pt <= 0.25:
                self.closure = 0.25
            else:
                self.closure = 0.0
            if self.pt > 0.45:
                self.retreat_goal = self.p_cmd + UP * 0.11
                self.set_phase("retreat")

        elif self.phase == "retreat":
            self.closure = 0.0
            self.move(self.retreat_goal, self.R_cmd.copy(), v=0.2)
            if sp[2] > self.retreat_goal[2] - 0.015 or self.pt > 1.5:
                self.set_phase("check")

        elif self.phase == "check":
            self.closure = 0.0
            if self.pt > 0.8:
                if self.is_on():
                    self.pt = 0.0
                else:
                    self.retry()

        # Cartesian phases: track p_cmd, with servo error compensation
        if cartesian:
            q = self.ik(self.p_cmd + self.ierr, self.R_cmd, self.q_cmd)
            self.q_cmd = self.q_cmd + np.clip(q - self.q_cmd, -0.08, 0.08)
        if self.phase in ("descend", "lower") and np.linalg.norm(self.p_cmd - sp) < 0.03:
            self.ierr += 0.06 * (self.p_cmd - sp)
            n = np.linalg.norm(self.ierr)
            if n > 0.03:
                self.ierr *= 0.03 / n
        return np.concatenate([self.q_cmd, [self.closure]])

    def place_step(self, sp, sR, tp, dp):
        tR = self.blocks[self.task["target"]]["R"]
        # level the held cube, and turn the hand to the planned heading
        k = int(np.argmax(np.abs(tR[2, :])))
        n = tR[:, k] * np.sign(tR[2, k])
        axis = np.cross(n, UP)
        s = np.linalg.norm(axis)
        dR = expmap(axis / s * np.arctan2(s, n[2])) if s > 1e-6 else np.eye(3)
        R_level = dR @ sR
        cur = np.arctan2(R_level[1, 0], R_level[0, 0])
        turn = (self.psi_place - cur + np.pi) % (2 * np.pi) - np.pi
        R_goal = expmap(UP * turn) @ R_level
        rel = sR.T @ (tp - sp)
        off = R_goal @ rel  # cube centre minus site
        top = dp + UP * (2 * self.h)
        xy_err = np.linalg.norm((tp - top)[:2])
        if self.phase == "carry":
            cube_goal = top + UP * 0.04
            done = self.follow(cube_goal - off + self.ierr, R_goal, speed=0.32)
            if done and (np.linalg.norm(tp - cube_goal) < 0.015 or self.path["t"] > self.path["T"] + 0.7):
                self.lower_h = 0.04
                self.set_phase("lower")
        else:
            if xy_err < 0.008 or self.lower_h > 0.025:
                self.lower_h = max(-0.004, self.lower_h - 0.07 * self.dt)
            elif self.pt > 2.0:
                self.lower_h = max(-0.004, self.lower_h - 0.02 * self.dt)
            cube_goal = top + UP * self.lower_h
            self.move(cube_goal - off, R_goal, v=0.2, w=0.8)
            gap = tp[2] - top[2]
            landed = gap < 0.002 and xy_err < 0.012
            if (landed and self.lower_h < 0.003) or (self.pt > 2.5 and gap < 0.006) or self.pt > 5.0:
                print("release at", np.round(tp - top, 4).tolist(), "t", round(self.pt, 2))
                self.set_phase("release")
