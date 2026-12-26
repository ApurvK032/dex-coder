import numpy as np
import mujoco

D2R = np.pi / 180.0


# grasp point shifts (towards the thumb, up, sideways) that keep the fingers clear
OFFSETS = ((0, 0, 0), (0, 0.008, 0), (0.012, 0, 0), (0, 0, 0.011), (0, 0, -0.011),
           (0.012, 0.008, 0), (0, 0.008, 0.011), (0, 0.008, -0.011),
           (0.012, 0.008, 0.011), (0.012, 0.008, -0.011),
           (0.022, 0, 0), (0.022, 0.008, 0), (0.022, 0.008, 0.011), (0.022, 0.008, -0.011))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def top_rot(yaw):
    """Grasp-site frame for a palm-down hand with fingers pointing along yaw."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


def log_rot(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(w)
    if s < 1e-9:
        return np.zeros(3)
    return w / s * th


def exp_rot(w):
    th = np.linalg.norm(w)
    if th < 1e-9:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.dc = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.adr = np.array(robot.arm_qpos_adr)
        self.hand_adr = np.array(robot.hand_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower, float)
        self.hi = np.array(robot.arm_upper, float)
        # the upper arm hits the torso when the shoulder rolls inwards
        self.hi[1] = min(self.hi[1], 0.08)
        self.arm_body = []
        for i in range(self.m.nbody):
            n = self.m.body(i).name
            self.arm_body.append(n.startswith("right_") and not any(k in n for k in ("hip", "knee", "ankle")))
        self.home = np.array(robot.home_arm, float)
        self.target = task["target"]
        # required clearance around bins and cubes when planning a grasp
        # (self.m is a private copy, used for kinematics only)
        self.clear = np.zeros(self.m.ngeom)
        for i in range(self.m.ngeom):
            n = self.m.body(self.m.geom_bodyid[i]).name
            if n.startswith("bin_"):
                self.clear[i] = 0.007
            elif n.startswith("block_") and n != "block_" + self.target:
                self.clear[i] = 0.004
        self.m.geom_margin[:] = np.maximum(self.m.geom_margin, self.clear)
        self.dest = task["destination"]
        self.bin = np.array(robot.bin_xy[self.dest], float)
        self.tz = robot.table_height
        self.hs = robot.block_half_size

        self.q_ik = self.home.copy()
        self.integ = np.zeros(7)
        self.closure = 0.0
        self.phase = None
        self.t_phase = 0.0
        self.cube_f = None
        self.attempts = 0
        self.p_des = None
        self.R_des = None
        self.grasp_yaw = 0.0
        self.offset = np.zeros(3)  # grasp point shift away from obstacles
        self.face = None  # filtered face-normal angle, modulo 90 degrees
        self.off_local = np.zeros(3)
        self.lower_goal = None
        self.failed = []  # (yaw, offset index) of grasps that did not work
        self.offset_id = 0

    # ---------------- kinematics ----------------
    def _fk(self, q):
        self.d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def _ik(self, p, R, q0, iters):
        q = np.clip(q0, self.lo, self.hi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        w = 0.25
        for i in range(iters + 1):
            pc, Rc = self._fk(q)
            ep = p - pc
            er = log_rot(R @ Rc.T)
            if i == iters or (np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 3e-3):
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dadr], w * jr[:, self.dadr]])
            e = np.r_[ep, w * er]
            # drop joints that sit on a limit and want to go further
            for _ in range(2):
                Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
                dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.03 * (self.home - q))
                stuck = ((q <= self.lo + 1e-6) & (dq < 0)) | ((q >= self.hi - 1e-6) & (dq > 0))
                if not stuck.any():
                    break
                J = J * (~stuck)[None, :]
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q, np.linalg.norm(ep), np.linalg.norm(er)

    # ---------------- planning ----------------
    def _face_angle(self, obs):
        """Angle (mod 90 deg) of a horizontal face normal of the target cube."""
        quat = np.array(obs["blocks"][self.target]["quat"], float)
        quat = quat / np.linalg.norm(quat)
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, quat)
        mat = mat.reshape(3, 3)
        vert = int(np.argmax(np.abs(mat[2, :])))
        ax = mat[:, (vert + 1) % 3]
        return np.arctan2(ax[1], ax[0]) % (np.pi / 2)

    def _collision_cost(self, obs, q, curl=0.0):
        """Penalty for the arm at q (fingers curled by fraction curl) touching
        anything but the target cube."""
        d = self.dc
        d.qpos[:] = obs["kin"].qpos
        d.qpos[self.adr] = q
        d.qpos[self.hand_adr] = [0, 0.25, 0, 1.5 * curl, 0.4 * curl, 1.5 * curl, 0.4 * curl]
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        mujoco.mj_collision(self.m, d)
        tname = "block_" + self.target
        cost = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            need = max(self.clear[c.geom1], self.clear[c.geom2])
            need = need if need > 0 else -0.001
            if c.dist > need or self.arm_body[b1] == self.arm_body[b2]:
                continue
            other = self.m.body(b2 if self.arm_body[b1] else b1).name
            if other == tname:
                continue
            hit = 3.0 + 300.0 * (-c.dist) if c.dist < -0.001 else 0.0
            cost = max(cost, hit + 150.0 * max(0.0, need - c.dist))
        return cost

    def _choose_grasp(self, obs):
        cube = self.cube_f
        others = [np.array(b["pos"]) for n, b in obs["blocks"].items() if n != self.target]
        best = None
        for k in range(-2, 3):
            yaw = self.face + k * np.pi / 2
            if yaw < -115 * D2R or yaw > 120 * D2R:
                continue
            R = top_rot(yaw)
            d = R[:, 0]
            pg = self._grasp_point(cube)
            pre = pg + np.array([0, 0, 0.085])
            q1, ep1, er1 = self._ik(pre, R, self.q_ik, 80)
            q2, ep2, er2 = self._ik(pg, R, q1, 40)
            cost = 200 * (ep1 * 0.4 + ep2) + 5 * (er1 * 0.4 + er2)
            cost += 0.5 * self._collision_cost(obs, q1)
            # small sideways / upward shifts that keep the fingers clear of neighbours
            off_best = None
            for j, (back, up, side) in enumerate(OFFSETS):
                off = np.array([0, 0, up]) - back * d + side * R[:, 2]
                c = 60 * up + 30 * back + 40 * abs(side)
                c += 2.5 * sum(j == fj and abs(wrap(yaw - fy)) < 0.3 for fy, fj in self.failed)
                if off_best is not None and c >= off_best[0]:
                    continue
                q3 = self._ik(pg + off, R, q2, 12)[0] if j else q2
                c += self._collision_cost(obs, q3)
                # the space the fingers sweep through while closing
                c += max(self._collision_cost(obs, q3, x) for x in (0.15, 0.3, 0.43, 0.55, 0.8))
                if off_best is None or c < off_best[0]:
                    off_best = (c, off, j)
                if c < 0.01:
                    break
            cost += off_best[0]
            for o in others:
                if o[2] > self.tz + 0.12:
                    continue
                for off, wgt, rad in ((-0.048, 100.0, 0.065), (-0.085, 40.0, 0.06), (0.06, 25.0, 0.06)):
                    pt = pg + off * d
                    dist = np.linalg.norm(o[:2] - pt[:2])
                    cost += wgt * max(0.0, rad - dist)
            cost += 0.6 * abs(wrap(yaw - 15 * D2R))
            cost += 1.0 * sum(abs(wrap(yaw - fy)) < 0.3 for fy, _ in self.failed)
            margin = np.minimum(q2 - self.lo, self.hi - q2)
            margin[1] = 1.0
            cost += 2.0 * np.sum(np.maximum(0, 0.1 - margin))
            if best is None or cost < best[0]:
                best = (cost, yaw, off_best[1], off_best[2])
        self.offset = best[2]
        self.offset_id = best[3]
        return best[1]

    def _grasp_point(self, cube):
        p = np.array(cube, float)
        p[2] = max(cube[2] + 0.008, self.tz + self.hs + 0.008)
        return p

    def _target_point(self):
        return self._grasp_point(self.cube_f) + self.offset

    # ---------------- motion ----------------
    def _start(self, phase, obs, p=None, R=None, speed=0.25, rspeed=1.8, tmin=0.3):
        self.phase = phase
        self.t_phase = obs["t"]
        self.p0 = self.p_des.copy()
        self.R0 = self.R_des.copy()
        self.p1 = self.p0.copy() if p is None else np.array(p, float)
        self.R1 = self.R0.copy() if R is None else np.array(R, float)
        w01 = log_rot(self.R1 @ self.R0.T)
        self.dur = max(tmin, np.linalg.norm(self.p1 - self.p0) / speed,
                       np.linalg.norm(w01) / rspeed)

    def _interp(self, t):
        s = np.clip((t - self.t_phase) / self.dur, 0, 1)
        s = 0.5 * s + 0.5 * s * s * (3 - 2 * s)
        self.p_des = self.p0 + s * (self.p1 - self.p0)
        self.R_des = exp_rot(s * log_rot(self.R1 @ self.R0.T)) @ self.R0

    def _arrived(self, obs, tol, extra):
        el = obs["t"] - self.t_phase
        if el < self.dur:
            return False
        err = np.linalg.norm(np.array(obs["grasp_site_pos"]) - self.p1)
        return (err < tol and el > self.dur + 0.1) or el > self.dur + extra

    def _begin_approach(self, obs):
        self.grasp_yaw = self._choose_grasp(obs)
        R = top_rot(self.grasp_yaw)
        pre = self._target_point() + np.array([0, 0, 0.085])
        # come from above: never cut low across the table towards the cube
        if self.p_des[2] < pre[2] - 0.01 and np.linalg.norm(self.p_des[:2] - pre[:2]) > 0.03:
            up = self.p_des.copy()
            up[2] = self.tz + 0.15
            self._start("rise", obs, up, None, speed=0.2)
        else:
            self._start("approach", obs, pre, R, speed=0.3)

    def _in_dest(self, pos):
        h = self.r.bin_inner_half_size
        return (abs(pos[0] - self.bin[0]) < h and abs(pos[1] - self.bin[1]) < h
                and pos[2] < self.tz + 0.05)

    def _retry(self, obs):
        self.attempts += 1
        self.failed.append((self.grasp_yaw, self.offset_id))
        self.p_des = np.array(obs["grasp_site_pos"], float)
        p = self.p_des.copy()
        p[2] = max(p[2], self.tz + 0.145)
        self._start("recover", obs, p, None, speed=0.2)

    # ---------------- main ----------------
    def act(self, obs):
        t = obs["t"]
        q_meas = np.array(obs["qpos"][:7], float)
        site = np.array(obs["grasp_site_pos"], float)
        smat = np.array(obs["grasp_site_mat"], float).reshape(3, 3)
        cube = np.array(obs["blocks"][self.target]["pos"], float)
        face = self._face_angle(obs)
        quarter = np.pi / 2
        if self.cube_f is None or np.linalg.norm(cube - self.cube_f) > 0.025:
            self.cube_f = cube.copy()
            self.face = face
        else:
            self.cube_f += 0.25 * (cube - self.cube_f)
            self.face = (self.face + 0.25 * ((face - self.face + quarter / 2) % quarter - quarter / 2)) % quarter

        if self.phase is None:
            self.p_des, self.R_des = self._fk(self.home)
            self._begin_approach(obs)

        ph = self.phase
        el = t - self.t_phase
        held_dist = np.linalg.norm(cube - site)
        fallen = cube[2] < self.tz - 0.01

        pg = None
        if ph in ("approach", "descend"):
            # track the filtered cube pose
            self.grasp_yaw += (self.face - self.grasp_yaw + quarter / 2) % quarter - quarter / 2
            self.R1 = top_rot(self.grasp_yaw)
            pg = self._target_point()

        if ph == "rise":
            self.closure = max(0.0, self.closure - 0.08)
            if self._arrived(obs, 0.03, 0.5):
                self._begin_approach(obs)
        elif ph == "approach":
            self.p1 = pg + np.array([0, 0, 0.085])
            self.closure = max(0.0, self.closure - 0.08)
            if self._arrived(obs, 0.012, 1.0):
                self._start("descend", obs, pg, None, speed=0.11, tmin=0.7)
        elif ph == "descend":
            self.p1 = pg
            self.closure = 0.0
            if self._arrived(obs, 0.006, 1.0):
                self._start("close", obs)
        elif ph == "close":
            self.closure = min(1.0, self.closure + 0.04)
            if np.linalg.norm(site - self.p_des) > 0.022:
                self._retry(obs)  # fingers are pushing against something
            elif self.closure >= 1.0 and el > 1.35:
                self.off_local = smat.T @ (cube - site)
                p = self.p_des.copy()
                p[2] = self.tz + 0.15
                self._start("lift", obs, p, None, speed=0.16, tmin=0.7)
        elif ph == "lift":
            self.closure = 1.0
            if self._arrived(obs, 0.03, 0.4):
                if cube[2] > self.tz + 0.09 and held_dist < 0.06:
                    self.off_local = smat.T @ (cube - site)
                    if self.dest == "left":
                        yaw = np.clip(self.grasp_yaw, -5 * D2R, 25 * D2R)
                    else:
                        yaw = np.clip(self.grasp_yaw, -30 * D2R, -8 * D2R)
                    R = top_rot(yaw)
                    p = np.array([self.bin[0], self.bin[1], self.tz + 0.15]) - R @ self.off_local
                    p[2] = self.tz + 0.15
                    self._start("carry", obs, p, R, speed=0.22, rspeed=1.0, tmin=0.7)
                else:
                    self._retry(obs)
        elif ph == "carry":
            self.closure = 1.0
            if held_dist > 0.07:
                self._retry(obs)
            elif self._arrived(obs, 0.015, 0.8):
                self.off_local = smat.T @ (cube - site)
                p = np.array([self.bin[0], self.bin[1], self.tz + 0.072]) - self.R_des @ self.off_local
                self.lower_goal = p.copy()
                self._start("lower", obs, p, None, speed=0.11, tmin=0.7)
        elif ph == "lower":
            self.closure = 1.0
            if held_dist > 0.07:
                self._retry(obs)
            elif el > self.dur:
                # servo the cube itself over the bin centre
                err = np.array([self.bin[0] - cube[0], self.bin[1] - cube[1],
                                self.tz + 0.072 - cube[2]])
                p = self.p1 + np.clip(0.15 * err, -0.003, 0.003)
                self.p1 = self.lower_goal + np.clip(p - self.lower_goal, -0.03, 0.03)
                good = np.linalg.norm(err[:2]) < 0.012 and cube[2] < self.tz + 0.087
                if el > self.dur + 0.2 and (good or el > self.dur + 1.5):
                    self._start("open", obs)
        elif ph == "open":
            self.closure = max(0.0, self.closure - 0.045)  # gentle: no flicking
            if self.closure <= 0.0 and el > 1.0:
                p = self.p_des.copy()
                p[2] = self.tz + 0.17
                self._start("retreat", obs, p, None, speed=0.14, tmin=0.6)
        elif ph == "retreat":
            self.closure = 0.0
            if el > self.dur + 1.0:
                if not self._in_dest(cube) and not fallen:
                    self.attempts += 1
                    self._begin_approach(obs)
        elif ph == "recover":
            if el > 0.2:
                self.closure = max(0.0, self.closure - 0.08)
            if self.closure <= 0.0 and self._arrived(obs, 0.03, 0.5):
                speed = np.linalg.norm(np.array(obs["blocks"][self.target]["linvel"]))
                if (speed < 0.05 or el > 2.0) and not fallen:
                    self.cube_f = cube.copy()
                    self.face = face
                    self._begin_approach(obs)

        self._interp(t)
        self.q_ik, _, _ = self._ik(self.p_des, self.R_des, self.q_ik, 8)

        # integral action against servo sag / lag
        e = self.q_ik - q_meas
        moving = (t - self.t_phase) < self.dur
        gain = 0.02 if moving else 0.1
        self.integ = np.clip(self.integ + gain * np.clip(e, -0.06, 0.06), -0.15, 0.15)
        q_cmd = np.clip(self.q_ik + self.integ, self.lo, np.array(self.r.arm_upper))
        return np.r_[q_cmd, self.closure]
