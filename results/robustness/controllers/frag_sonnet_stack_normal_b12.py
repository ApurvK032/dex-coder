"""Closed-loop pick-and-stack controller for the G1 right arm + Dex3 hand."""
import numpy as np
import mujoco

CUBE = 0.05
HOVER_Z = 0.895          # grasp-site height for travelling
GRASP_DZ = 0.006         # grasp site above the cube centre when grasping
GRASP_BACK = 0.006       # shift away from the cube on the thumb side


def rot_from(psi, pitch=0.0):
    """Grasp-site frame for a palm-down hand with finger direction at heading psi."""
    x = np.array([np.cos(psi) * np.cos(pitch), np.sin(psi) * np.cos(pitch), -np.sin(pitch)])
    z = np.array([-np.sin(psi), np.cos(psi), 0.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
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


def quat_mat(q):
    m = np.zeros(9)
    q = np.asarray(q, float)
    mujoco.mju_quat2Mat(m, q / np.linalg.norm(q))
    return m.reshape(3, 3)


def face_yaw(quat):
    """Yaw (mod 90 deg) of a cube resting on any face."""
    R = quat_mat(quat)
    up = int(np.argmax(np.abs(R[2])))
    a = R[:, (up + 1) % 3]
    return np.arctan2(a[1], a[0])


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.hqa = np.array(robot.hand_qpos_adr)
        self.cube_geoms = {}
        for c in task["block_xy"]:
            self.cube_geoms[c] = self.m.geom("block_" + c).id
        self.failed = []
        self.hover = HOVER_Z
        self.bin_geoms = {g for g in range(self.m.ngeom)
                          if self.m.body(int(self.m.geom_bodyid[g])).name.startswith("bin")}
        self.gname = [self.m.body(int(self.m.geom_bodyid[g])).name for g in range(self.m.ngeom)]
        self.qa = np.array(robot.arm_qpos_adr)
        self.da = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.hi[1] = 0.0          # shoulder roll further inward runs the upper arm into the torso
        self.home = np.array(robot.home_arm)
        self.dt = robot.control_dt
        self.pick = task["target"]
        self.dest = task["destination"]
        self.est = {}
        self.q_ref = None
        self.bias = np.zeros(7)
        self.closure = 0.0
        self.phase = None
        self.attempt = 0
        self.log = True

    # ------------------------------------------------------------------ IK
    def ik(self, pos, R, q0, iters=12):
        q = q0.copy()
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        d = self.d
        for _ in range(iters):
            d.qpos[self.qa] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            ep = pos - d.site_xpos[self.sid]
            er = rotvec(R @ d.site_xmat[self.sid].reshape(3, 3).T)
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3:
                break
            mujoco.mj_jacSite(self.m, d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.da], 0.3 * jr[:, self.da]])
            e = np.r_[ep, 0.3 * er]
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.025 * (self.home - q))
            q = np.clip(q + np.clip(dq, -0.25, 0.25), self.lo, self.hi)
        d.qpos[self.qa] = q
        mujoco.mj_kinematics(self.m, d)
        err = np.linalg.norm(pos - d.site_xpos[self.sid])
        rerr = np.linalg.norm(rotvec(R @ d.site_xmat[self.sid].reshape(3, 3).T))
        return q, err, rerr

    # ------------------------------------------------------------ perception
    def update_est(self, obs):
        for k, b in obs["blocks"].items():
            p = np.array(b["pos"], float)
            q = np.array(b["quat"], float)
            if k not in self.est or np.linalg.norm(p - self.est[k][0]) > 0.015:
                self.est[k] = [p, q]
            else:
                self.est[k][0] = self.est[k][0] + 0.4 * (p - self.est[k][0])
                self.est[k][1] = q

    def pos(self, name):
        return self.est[name][0]

    def stacked(self):
        a, b = self.pos(self.pick), self.pos(self.dest)
        return np.linalg.norm(a[:2] - b[:2]) < 0.019 and abs(a[2] - b[2] - CUBE) < 0.009

    # -------------------------------------------------------------- planning
    def self_hit(self, q):
        """True if the arm in pose q touches the robot's own body."""
        d = self.d
        d.qpos[self.qa] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        mujoco.mj_collision(self.m, d)
        for i in range(d.ncon):
            a, b = self.gname[d.contact[i].geom1], self.gname[d.contact[i].geom2]
            if any(s in a or s in b for s in ("torso", "pelvis", "hip", "waist")) and "right_" in a + b:
                return True
        return False

    def pose_cost(self, psi, xy, heights):
        """Penalty for reachability of a palm-down pose at heading psi."""
        cost = 0.0
        R = rot_from(psi)
        q = self.home
        for h in heights:
            q, e, re = self.ik(np.r_[xy, h], R, q, 60)
            cost += 200 * e + 8 * re
            margin = np.min(np.minimum(q - self.lo, self.hi - q))
            cost += max(0.0, 0.2 - margin) * 3
            if self.self_hit(q):
                cost += 4.0
        return cost

    def crowding(self, psi, obs):
        """Penalty for the hand touching (or nearly touching) other cubes while grasping."""
        p = self.pos(self.pick)
        xh = np.array([np.cos(psi), np.sin(psi), 0.0])
        g = p - GRASP_BACK * xh + np.array([0, 0, GRASP_DZ])
        R = rot_from(psi)
        q, _, _ = self.ik(g, R, self.home, 60)
        d = self.d
        cost = 0.0
        opened = np.array([0, 0.25, 0, 0, 0, 0, 0.0])
        curl = np.array([0, 0, 0, 1.0, 0.3, 1.0, 0.3])
        poses = [(g, q, opened)]
        q_up, _, _ = self.ik(g + [0, 0, 0.035], R, q, 20)
        poses.append((g + [0, 0, 0.035], q_up, opened))
        poses += [(g, q, opened + f * curl) for f in (0.3, 0.6, 0.9, 1.2)]
        for margin, weight in ((0.0, 3.0), (0.009, 1.0)):
            for gid in [*self.cube_geoms.values(), *self.bin_geoms]:
                self.m.geom_margin[gid] = margin
            for _, qa, qh in poses:
                d.qpos[:] = obs["kin"].qpos
                d.qpos[self.qa] = qa
                d.qpos[self.hqa] = qh
                mujoco.mj_kinematics(self.m, d)
                mujoco.mj_comPos(self.m, d)
                mujoco.mj_collision(self.m, d)
                hit = set()
                for i in range(d.ncon):
                    a, b = d.contact[i].geom1, d.contact[i].geom2
                    for name, gid in self.cube_geoms.items():
                        other = b if a == gid else a if b == gid else None
                        if other is not None and name != self.pick and "right_" in self.gname[other]:
                            hit.add(name)
                    for x, y in ((a, b), (b, a)):
                        if x in self.bin_geoms and "right_" in self.gname[y]:
                            hit.add("bin")
                cost += weight * len(hit)
        for gid in [*self.cube_geoms.values(), *self.bin_geoms]:
            self.m.geom_margin[gid] = 0.0
        return cost

    def choose_pick_heading(self, obs):
        p = self.pos(self.pick)
        d = self.pos(self.dest)
        yaw = face_yaw(self.est[self.pick][1])
        cands = [(0.0, yaw + k * np.pi / 2) for k in range(-4, 5)]
        # slightly skewed grips, only worth it when the square ones are blocked
        cands += [(1.5, yaw + k * np.pi / 2 + s) for k in range(-4, 5) for s in (-0.3, 0.3)]
        scored = []
        for extra, psi in cands:
            psi = (psi + np.pi) % (2 * np.pi) - np.pi
            if not np.radians(-85) <= psi <= np.radians(105):
                continue
            score = extra + 0.6 * abs(psi - np.radians(10))
            # vary the choice between retries
            score += sum(2.0 for f in self.failed if abs(f - psi) < 0.2)
            scored.append((score, psi))
        best = None
        for score, psi in sorted(scored):
            if best is not None and score >= best[0]:
                break
            score += self.pose_cost(psi, p[:2], (p[2] + GRASP_DZ, HOVER_Z))
            score += self.crowding(psi, obs)
            # can the cube also be placed from a similar heading?
            score += 0.5 * min(self.pose_cost(psi, d[:2], (d[2] + CUBE + 0.04, d[2] + CUBE)), 4.0)
            if best is None or score < best[0]:
                best = (score, psi)
        return best[1]

    def choose_place_heading(self):
        d = self.pos(self.dest)
        # heading that leaves the held cube square with the destination
        rel = face_yaw(self.est[self.pick][1]) - self.psi_ref
        aligned = face_yaw(self.est[self.dest][1]) - rel
        cands = [(0.0, aligned + k * np.pi / 2) for k in range(-4, 5)]
        cands += [(0.8, self.psi_ref), (1.2, 0.0), (1.4, np.radians(25))]
        best = None
        for extra, psi in cands:
            psi = (psi + np.pi) % (2 * np.pi) - np.pi
            if not np.radians(-85) <= psi <= np.radians(105):
                continue
            score = extra + 0.5 * abs(psi - self.psi_ref)
            score += self.pose_cost(psi, d[:2], (d[2] + CUBE + 0.04, d[2] + CUBE + GRASP_DZ))
            if best is None or score < best[0]:
                best = (score, psi)
        return best[1]

    def set_phase(self, name, t):
        if self.log:
            print(f"t={t:.2f} phase {name}")
        self.phase = name
        self.t0 = t
        self.count = 0

    def plan_pick(self, t, obs):
        self.psi_goal = self.choose_pick_heading(obs)
        self.failed.append(self.psi_goal)
        # travel above any stack that is on the table
        self.hover = float(np.clip(max(v[0][2] for v in self.est.values()) + 0.09, HOVER_Z, 0.94))
        self.tilt = np.zeros(3)
        self.attempt += 1
        self.set_phase("approach", t)

    def pick_goal(self):
        p = self.pos(self.pick)
        xh = np.array([np.cos(self.psi_goal), np.sin(self.psi_goal)])
        xy = p[:2] - GRASP_BACK * xh
        return np.r_[xy, p[2] + GRASP_DZ]

    # --------------------------------------------------------------- control
    def advance(self, goal_pos, speed, turn=2.0):
        """Move the Cartesian reference toward the goal; True once it has arrived."""
        d = goal_pos - self.p_ref
        n = np.linalg.norm(d)
        step = min(speed * self.dt, 0.25 * n + 0.003)
        if n <= step:
            self.p_ref = goal_pos.copy()
        else:
            self.p_ref = self.p_ref + d / n * step
        dpsi = self.psi_goal - self.psi_ref
        self.psi_ref += np.clip(dpsi, -turn * self.dt, turn * self.dt)
        return n <= step + 1e-9 and abs(dpsi) <= turn * self.dt + 1e-9

    def act(self, obs):
        t = obs["t"]
        self.update_est(obs)
        q_meas = np.array(obs["qpos"][:7])
        site = np.array(obs["grasp_site_pos"])
        mat = np.array(obs["grasp_site_mat"]).reshape(3, 3)
        if self.q_ref is None:
            self.q_ref = np.array(obs["arm_target"], float)
            self.p_ref = site.copy()
            self.psi_ref = np.arctan2(mat[1, 0], mat[0, 0])
            self.psi_goal = self.psi_ref
            self.tilt = np.zeros(3)
            self.plan_pick(t, obs)

        cube = self.pos(self.pick)
        dest = self.pos(self.dest)
        el = t - self.t0
        ph = self.phase
        holding_dist = np.linalg.norm(cube - site)

        if ph == "approach":
            self.closure = max(0.0, self.closure - 0.06)
            g = self.pick_goal()
            hover = np.r_[g[:2], max(self.hover, g[2] + 0.07)]
            # rise first if low and far from the target column
            if self.p_ref[2] < self.hover - 0.03 and np.linalg.norm(self.p_ref[:2] - g[:2]) > 0.03:
                hover = np.r_[self.p_ref[:2], self.hover]
                self.advance(hover, 0.3)
            elif self.advance(hover, 0.35):
                err = np.linalg.norm(site - hover)
                if err < 0.012 or el > 3.0:
                    self.set_phase("descend", t)
        elif ph == "descend":
            self.closure = 0.0
            g = self.pick_goal()
            arrived = self.advance(g, 0.15)
            exy = np.linalg.norm(site[:2] - g[:2])
            if arrived:
                self.count += 1
                if (exy < 0.006 and abs(site[2] - g[2]) < 0.008 and self.count > 3) or self.count > 25:
                    self.set_phase("close", t)
        elif ph == "close":
            self.closure = min(1.0, self.closure + 0.05)
            if el > 1.1:
                self.set_phase("lift", t)
        elif ph == "lift":
            self.closure = 1.0
            goal = np.r_[self.p_ref[:2], self.hover + 0.005]
            arrived = self.advance(goal, 0.2)
            if arrived and el > 0.3:
                if cube[2] > self.r.table_height + 0.05 and holding_dist < 0.045:
                    self.psi_goal = self.choose_place_heading()
                    self.offset = cube - site
                    self.corr = np.zeros(2)
                    self.set_phase("carry", t)
                elif el > 1.0:
                    self.plan_pick(t, obs)
        elif ph in ("carry", "lower"):
            self.closure = 1.0
            if holding_dist > 0.06:
                self.plan_pick(t, obs)
            else:
                self.offset = self.offset + 0.3 * ((cube - site) - self.offset)
                # keep the held cube level
                R = quat_mat(self.est[self.pick][1])
                i = int(np.argmax(np.abs(R[2])))
                n = R[:, i] * np.sign(R[2, i])
                ax = np.cross(n, [0, 0, 1.0])
                # only the tilt the wrist can fix (the pinch axis swings freely)
                zh = mat[:, 2]
                self.tilt = self.tilt + 0.03 * (ax @ zh) * zh
                nt = np.linalg.norm(self.tilt)
                if nt > 0.2:
                    self.tilt *= 0.2 / nt
                top = dest[2] + CUBE
                # integrate away whatever placement error is left once nearly there
                if np.linalg.norm(cube[:2] - dest[:2]) < 0.04:
                    self.corr = np.clip(self.corr + 0.04 * (dest[:2] - cube[:2]), -0.025, 0.025)
                xy = dest[:2] - self.offset[:2] + self.corr
                if ph == "carry":
                    goal = np.r_[xy, max(self.hover, top + 0.04 - self.offset[2])]
                    if self.advance(goal, 0.3, 1.5):
                        exy = np.linalg.norm(cube[:2] - dest[:2])
                        self.count += 1
                        if (exy < 0.006 and self.count > 4) or self.count > 30:
                            self.set_phase("lower", t)
                            self.zcmd = self.p_ref[2]
                else:
                    exy = np.linalg.norm(cube[:2] - dest[:2])
                    height = cube[2] - top
                    if exy < 0.01 or height > 0.02 or el > 2.0:
                        self.zcmd -= self.dt * (0.08 if height > 0.015 else 0.03)
                    self.zcmd = max(self.zcmd, top - self.offset[2] - 0.006)
                    self.advance(np.r_[xy, self.zcmd], 0.15)
                    if height < 0.0018:
                        self.count += 1
                    else:
                        self.count = 0
                    if self.count >= 5 or el > 4.0:
                        self.set_phase("release", t)
        elif ph == "release":
            # thumb lets go quickly, then the fingers uncurl slowly so they don't drag the cube
            self.closure = max(0.0, self.closure - (0.05 if self.closure > 0.6 else 0.012))
            if self.closure <= 0.0 and el > 1.1:
                self.set_phase("retreat", t)
                self.retreat_goal = np.r_[self.p_ref[:2], max(HOVER_Z + 0.01, self.p_ref[2] + 0.06)]
        elif ph == "retreat":
            self.closure = 0.0
            if self.advance(self.retreat_goal, 0.12) and el > 1.0:
                self.set_phase("check", t)
        elif ph == "check":
            self.closure = 0.0
            if self.stacked():
                self.count = 0
            else:
                self.count += 1
                if self.count > 8:
                    self.failed = []
                    self.plan_pick(t, obs)

        # reference pose -> joint targets
        R = expmap(self.tilt) @ rot_from(self.psi_ref)
        self.q_ref, e, re = self.ik(self.p_ref, R, self.q_ref, 10)
        # integral action against servo sag
        if t > 0.2:
            err = self.q_ref - q_meas
            moving = np.abs(self.q_ref - np.array(obs["arm_target"]) + self.bias)
            gain = np.where(moving < 0.03, 0.08, 0.0)
            self.bias = np.clip(self.bias + gain * np.clip(err, -0.05, 0.05), -0.15, 0.15)
        cmd = np.clip(self.q_ref + self.bias, self.lo, self.hi)
        return np.r_[cmd, self.closure]
