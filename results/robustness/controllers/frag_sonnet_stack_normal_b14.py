import numpy as np
import mujoco

PITCH = np.radians(5.0)
CARRY_Z = 0.915
# (grasp height above cube center, hand pitch, cost)
GRASPS = ((0.005, PITCH, 0.0, 0.0), (0.016, PITCH, 0.3, 0.0), (0.018, np.radians(-12.0), 0.5, 0.0),
          (0.005, PITCH, 0.6, -0.012), (0.005, PITCH, 0.6, 0.012), (0.027, PITCH, 1.8, 0.0))
# the last column is a sideways offset of the hand, away from a neighbor cube


def rot_from(psi, pitch=PITCH):
    """Grasp-site frame: fingers (x) heading psi, palm (y) facing down."""
    c, s = np.cos(psi), np.sin(psi)
    x = np.array([c * np.cos(pitch), s * np.cos(pitch), -np.sin(pitch)])
    y = np.array([-c * np.sin(pitch), -s * np.sin(pitch), -np.cos(pitch)])
    return np.column_stack([x, y, np.cross(x, y)])


def rotvec(Rt, R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (Rt @ R.T).flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def wrap90(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


def is_arm_body(n):
    return n.startswith("right_") and ("hand" in n or "wrist" in n or "elbow" in n or "shoulder_yaw" in n)


class Controller:
    def __init__(self, robot, task):
        self.robot, self.task = robot, task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.adr = list(robot.arm_qpos_adr)
        self.hadr = list(robot.hand_qpos_adr)
        self.dof = list(robot.arm_dof_adr)
        self.lo, self.hi = robot.arm_lower, robot.arm_upper
        self.home = np.array(robot.home_arm, float)
        self.dt = robot.control_dt
        self.target = task["target"]
        self.dest = task["destination"]
        self.q = None
        self.closure = 0.0
        self.phase = "start"
        self.t_phase = 0.0
        self.blk = {}
        self.bias = np.zeros(3)
        self.retries = 0
        self.tried = []
        self.place_tried = []
        self.pitch = PITCH
        self.still = 0
        self.zsum, self.nz, self.zbias = 0.0, 0, 0.0
        self.posture = self.home
        self.seeds = [
            self.home,
            np.array([0.3, -0.3, 0.0, -0.3, -1.2, -0.8, 0.0]),
            np.array([0.2, -0.7, 0.3, 0.0, -1.2, -0.8, -0.2]),
        ]
        self.body_names = [self.m.body(self.m.geom_bodyid[g]).name for g in range(self.m.ngeom)]
        for g, n in enumerate(self.body_names):
            if is_arm_body(n):
                self.m.geom_margin[g] = 0.004

    # ---------------- kinematics ----------------
    def fk(self, q):
        self.d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=8, posture=None):
        q = q0.copy()
        if posture is None:
            posture = self.posture
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            pc, Rc = self.fk(q)
            ep = p - pc
            er = rotvec(R, Rc)
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dof], 0.3 * jr[:, self.dof]])
            e = np.r_[ep, 0.3 * er]
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            null = (np.eye(7) - Ji @ J) @ (0.05 * (posture - q))
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 0.003 and np.abs(null).max() < 0.005:
                break
            dq = Ji @ e + null
            # joints pushed into a limit are frozen and the step re-solved
            stuck = ((q <= self.lo + 1e-4) & (dq < 0)) | ((q >= self.hi - 1e-4) & (dq > 0))
            if stuck.any():
                J2 = J * (~stuck)
                Ji = J2.T @ np.linalg.inv(J2 @ J2.T + 1e-4 * np.eye(6))
                dq = Ji @ e + (np.eye(7) - Ji @ J2) @ (0.05 * (posture - q) * (~stuck))
                dq[stuck] = 0.0
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q

    # ---------------- collision-aware planning ----------------
    def hand_q(self, c):
        a = min(1.0, c / 0.5)
        s = max(0.0, (c - 0.5) / 0.5)
        return np.array([0.0, 0.25 - 0.75 * s, -0.4 * s, 1.5 * a, 0.4 * a, 1.5 * a, 0.4 * a])

    def collision_cost(self, q, closure, ignore):
        m, d = self.m, self.d
        d.qpos[:] = self.qpos_full
        d.qpos[self.adr] = q
        d.qpos[self.hadr] = self.hand_q(closure)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_collision(m, d)
        found = {}
        for k in range(d.ncon):
            g1, g2 = d.contact[k].geom
            n1, n2 = self.body_names[g1], self.body_names[g2]
            r1, r2 = is_arm_body(n1), is_arm_body(n2)
            if r1 == r2:
                continue
            o = n2 if r1 else n1
            if o.startswith("right_") or any(o == "block_" + c for c in ignore):
                continue
            if "torso" in o or "waist" in o or "hip" in o or "pelvis" in o:
                found[o] = 4.0
            else:
                found[o] = 0.5 if o in ("table", "world") else 2.0
        return sum(found.values())

    def evaluate(self, p, R, closures, ignore, lift=0.08):
        best = None
        for q0 in self.seeds:
            q = self.ik(p, R, q0, iters=80, posture=q0)
            pc, Rc = self.fk(q)
            cost = np.linalg.norm(p - pc) * 200 + np.linalg.norm(rotvec(R, Rc)) * 4
            margin = np.min(np.minimum(q - self.lo, self.hi - q)[[0, 1, 2, 3, 5, 6]])
            cost += 2 * max(0, 0.15 - margin)
            cost += 0.08 * np.linalg.norm(q - self.home)
            if best is not None and cost >= best[0]:
                continue
            for c in closures:
                cost += self.collision_cost(q, c, ignore)
            up = p + np.array([0, 0, lift])
            qu = self.ik(up, R, q, iters=30, posture=q)
            pc, Rc = self.fk(qu)
            cost += np.linalg.norm(up - pc) * 50 + np.linalg.norm(rotvec(R, Rc))
            cost += self.collision_cost(qu, closures[0], ignore)
            if best is None or cost < best[0]:
                best = (cost, q)
        return best

    def plan_grasp(self, cube, cyaw):
        best = None
        for k in range(-4, 5):
            psi = cyaw + k * np.pi / 2
            deg = np.degrees(psi)
            if deg < -100 or deg > 130:
                continue
            for dz, pitch, penalty, lat in GRASPS:
                R = rot_from(psi, pitch)
                cost, q = self.evaluate(cube + [0, 0, dz] + lat * R[:, 2], R,
                                        (0.0, 0.15, 0.25, 0.35, 0.5), [self.target])
                cost += 0.15 * (psi - 0.35) ** 2 + penalty
                for tpsi, tdz in self.tried:
                    if abs(tpsi - psi) < 0.3 and abs(tdz - dz) < 0.004:
                        cost += 1.0
                if best is None or cost < best[0]:
                    best = (cost, psi, dz, pitch, q, lat)
        if best is None:  # only with a broken observation
            best = (0.0, 0.35, 0.005, PITCH, self.home, 0.0)
        _, self.psi, self.dz, self.pitch, self.posture, self.lat = best
        # after a failed grasp, reach a bit lower (the height may be misjudged)
        self.dz_used = max(0.001, self.dz - 0.006 * min(self.retries, 2))
        self.tried.append((self.psi, self.dz))

    def plan_place(self, base, cube_goal, off_local, prefer):
        best = None
        for k in range(-4, 5):
            psi = base + k * np.pi / 2
            deg = np.degrees(psi)
            if deg < -100 or deg > 130:
                continue
            R = rot_from(psi, self.pitch)
            cost, q = self.evaluate(cube_goal - R @ off_local, R, (0.5, 0.25, 0.0), [self.target, self.dest])
            cost += 0.15 * (psi - prefer) ** 2
            if any(abs(psi - tp) < 0.3 for tp in self.place_tried):
                cost += 3.0
            if best is None or cost < best[0]:
                best = (cost, psi, q)
        if best is None:
            best = (0.0, prefer, self.posture)
        _, self.place_psi, self.posture = best

    # ---------------- state ----------------
    def set_phase(self, name, t):
        self.phase = name
        self.t_phase = t
        self.still = 0

    def on_top(self):
        a, b = self.blk[self.target][0], self.blk[self.dest][0]
        return np.linalg.norm(a[:2] - b[:2]) < 0.019 and abs(a[2] - b[2] - 0.05) < 0.008

    def observe_blocks(self, obs):
        # all cubes start on the table, whose height is known: estimate a height error
        if self.nz < 36:
            for b in obs["blocks"].values():
                r = float(b["pos"][2]) - (self.robot.table_height + self.robot.block_half_size)
                if abs(r) < 0.015:
                    self.zsum += r
                    self.nz += 1
        self.zbias = self.zsum / self.nz if self.nz else 0.0
        for c, b in obs["blocks"].items():
            p = np.array(b["pos"], float) - [0, 0, self.zbias]
            yaw = float(b["yaw"])
            if c not in self.blk:
                self.blk[c] = [p, yaw]
            else:
                old, oy = self.blk[c]
                jump = np.linalg.norm(p - old)
                # average sensor noise, but follow real motion at once
                alpha = 0.25 if jump < 0.022 else 1.0
                dyaw = (yaw - oy + np.pi) % (2 * np.pi) - np.pi
                dyaw = wrap90(dyaw)
                self.blk[c] = [old + alpha * (p - old), oy + alpha * dyaw]

    # ---------------- main ----------------
    def act(self, obs):
        try:
            return self.step(obs)
        except Exception as exc:  # hold still rather than end the episode
            print("error:", repr(exc))
            q = self.q if self.q is not None else np.array(obs["arm_target"], float)
            return np.r_[q, self.closure]

    def step(self, obs):
        t = obs["t"]
        site = np.array(obs["grasp_site_pos"], float)
        smat = np.array(obs["grasp_site_mat"], float).reshape(3, 3)
        self.qpos_full = np.array(obs["kin"].qpos)
        self.observe_blocks(obs)
        if self.q is None:
            self.q = np.array(obs["arm_target"], float)
            self.ref_p, self.ref_R = self.fk(self.q)
            self.goal_p, self.goal_R = self.ref_p.copy(), self.ref_R.copy()
            self.err_s = site - self.ref_p

        # smooth the measured hand position relative to the reference (no motion lag)
        self.err_s = 0.5 * self.err_s + 0.5 * (site - self.ref_p)
        site = self.ref_p + self.err_s
        cube, cyaw = self.blk[self.target]
        dcube, dyaw = self.blk[self.dest]
        el = t - self.t_phase
        speed, wspeed = 0.3, 1.8
        integrate = False
        ref_done = (np.linalg.norm(self.goal_p - self.ref_p) < 1e-3
                    and np.linalg.norm(rotvec(self.goal_R, self.ref_R)) < 0.02)

        if self.phase == "start":
            self.plan_grasp(cube, cyaw)
            self.bias[:] = 0
            self.set_phase("above", t)
            el = 0.0

        if self.phase == "above":
            self.goal_R = rot_from(self.psi, self.pitch)
            side = self.lat * self.goal_R[:, 2]
            base = cube + side + [0, 0, 0.085]
            # if low and far away, climb first
            if np.linalg.norm(self.ref_p[:2] - base[:2]) > 0.05 and self.ref_p[2] < 0.89:
                self.goal_p = np.array([self.ref_p[0], self.ref_p[1], 0.92])
            else:
                self.goal_p = base
            integrate = np.linalg.norm(self.ref_p - base) < 0.03
            self.closure = max(0.0, self.closure - 0.08)
            if (np.linalg.norm(site - base) < 0.014 and np.linalg.norm(rotvec(self.goal_R, smat)) < 0.12) or el > 4.5:
                self.set_phase("descend", t)

        elif self.phase == "descend":
            psi_now = cyaw + np.round((self.psi - cyaw) / (np.pi / 2)) * np.pi / 2
            self.goal_R = rot_from(psi_now, self.pitch)
            aim = cube + self.lat * self.goal_R[:, 2]
            self.goal_p = aim + [0, 0, self.dz_used]
            speed = 0.12
            integrate = True
            xy = np.linalg.norm(site[:2] - aim[:2])
            # stay above until laterally aligned
            if xy > 0.012 and site[2] < cube[2] + 0.07 and el < 2.5:
                self.goal_p = aim + [0, 0, 0.075]
            elif (ref_done and xy < 0.007 and abs(site[2] - self.goal_p[2]) < 0.007):
                self.still += 1
            if self.still >= 3 or el > 4:
                self.goal_p = self.ref_p.copy()
                self.set_phase("close", t)

        elif self.phase == "close":
            self.closure = min(1.0, self.closure + 0.04)
            if el > 1.3:
                self.goal_p = np.array([self.ref_p[0], self.ref_p[1], CARRY_Z])
                self.set_phase("lift", t)

        elif self.phase == "lift":
            self.closure = 1.0
            speed = 0.15
            self.goal_p[2] = CARRY_Z
            if el > 0.7 and cube[2] < site[2] - 0.055:
                self.fail(t, "lost in lift")
            elif (site[2] > CARRY_Z - 0.025 and ref_done) or el > 2.5:
                if np.linalg.norm(cube - site) < 0.045:
                    self.begin_transport(t, cube, cyaw, dcube, dyaw, smat, site)
                else:
                    self.fail(t, "not held")

        elif self.phase in ("transport", "lower"):
            self.closure = 1.0
            # cube offset in the hand frame, measured
            raw = np.array(obs["blocks"][self.target]["pos"], float) - [0, 0, self.zbias]
            off = smat.T @ (raw - np.array(obs["grasp_site_pos"], float))
            self.off = self.off + 0.15 * (off - self.off)
            cube = site + smat @ self.off  # held cube, without filter lag
            self.goal_R = rot_from(self.place_psi, self.pitch)
            carry = dcube[2] + 0.05
            if np.linalg.norm(cube - site) > 0.06:
                self.fail(t, "lost in carry")
            elif self.phase == "transport":
                want = np.array([dcube[0], dcube[1], CARRY_Z])
                self.goal_p = want - self.goal_R @ self.off
                self.goal_p[2] = CARRY_Z
                speed = 0.22
                wspeed = 1.0
                integrate = np.linalg.norm(self.ref_p[:2] - self.goal_p[:2]) < 0.04
                aligned = (np.linalg.norm(cube[:2] - dcube[:2]) < 0.009
                           and np.linalg.norm(rotvec(self.goal_R, smat)) < 0.12)
                if (aligned and ref_done) or el > 5.5:
                    self.set_phase("lower", t)
                    self.z_cmd = self.ref_p[2]
            else:
                integrate = True
                speed = 0.1
                dxy = np.linalg.norm(cube[:2] - dcube[:2])
                zerr = cube[2] - carry
                if zerr > 0.025:
                    # fast while clear of the lower cube
                    if dxy < 0.02:
                        self.z_cmd -= 0.08 * self.dt
                elif zerr > -0.001:
                    if dxy < 0.008 or el > 4:
                        self.z_cmd -= 0.025 * self.dt
                elif dxy > 0.012:
                    self.z_cmd += 0.03 * self.dt
                self.z_cmd = max(self.z_cmd, carry - (self.goal_R @ self.off)[2] - 0.008)
                want = np.array([dcube[0], dcube[1], 0])
                self.goal_p = want - self.goal_R @ self.off
                self.goal_p[2] = self.z_cmd
                floor = self.z_cmd <= carry - (self.goal_R @ self.off)[2] - 0.007
                if (zerr < 0.002 and dxy < 0.013) or floor or el > 6:
                    self.still += 1
                else:
                    self.still = 0
                if el > 6 and dxy > 0.018 and len(self.place_tried) < 2:
                    # cannot get there with this wrist angle: try another
                    print("replace t=%.2f dxy=%.3f psi=%.0f" % (t, dxy, np.degrees(self.place_psi)))
                    self.place_tried.append(self.place_psi)
                    self.begin_transport(t, cube, cyaw, dcube, dyaw, smat, site)
                elif self.still >= 6:
                    self.goal_p = self.ref_p.copy()
                    self.release_p = self.ref_p.copy()
                    self.release_x = self.ref_R[:, 0] * [1, 1, 0]
                    self.set_phase("release", t)

        elif self.phase == "release":
            # open briskly: a slow release lets the fingers drag a low-held cube
            self.closure = max(0.0, self.closure - 0.08)
            if self.closure < 0.45:
                # lift a little while the fingers uncurl so they do not drag the cube
                self.goal_p = self.release_p + 0.007 * self.release_x + [0, 0, 0.022]
                speed = 0.04
            if self.closure <= 0.0 and el > 1.2:
                self.goal_p = self.ref_p + [0, 0, 0.1]
                self.set_phase("retreat", t)

        elif self.phase == "retreat":
            self.closure = 0.0
            speed = 0.12
            if (ref_done and el > 1.0) or el > 2.0:
                self.set_phase("done", t)

        elif self.phase == "recover":
            self.closure = max(0.0, self.closure - 0.04)
            if self.closure > 0.3:
                self.goal_p = self.ref_p.copy()
            else:
                self.goal_p = np.array([self.ref_p[0], self.ref_p[1], max(self.ref_p[2], 0.91)])
            speed = 0.15
            if self.closure <= 0 and el > 1.0:
                self.set_phase("start", t)

        elif self.phase == "done":
            self.closure = 0.0
            # success would have ended the episode, so after a while try again
            if (el > 1.0 and not self.on_top()) or el > 3.0:
                self.tried = []
                self.set_phase("start", t)

        # reference motion
        dp = self.goal_p - self.ref_p
        dist = np.linalg.norm(dp)
        if dist > 0:
            step = min(dist, speed * self.dt, max(dist * 5 * self.dt, 0.02 * self.dt))
            self.ref_p = self.ref_p + dp / dist * step
        w = rotvec(self.goal_R, self.ref_R)
        ang = np.linalg.norm(w)
        if ang > 1e-6:
            a = min(ang, wspeed * self.dt)
            quat = np.zeros(4)
            mujoco.mju_axisAngle2Quat(quat, w / ang, a)
            Rm = np.zeros(9)
            mujoco.mju_quat2Mat(Rm, quat)
            self.ref_R = Rm.reshape(3, 3) @ self.ref_R
        if integrate:
            e = self.ref_p - site
            if np.linalg.norm(e) < 0.05:
                self.bias = np.clip(self.bias + 0.07 * e, -0.05, 0.05)
        q_des = self.ik(self.ref_p + self.bias, self.ref_R, self.q, iters=6)
        self.q = self.q + np.clip(q_des - self.q, -0.079, 0.079)
        return np.r_[self.q, self.closure]

    def begin_transport(self, t, cube, cyaw, dcube, dyaw, smat, site):
        self.off = smat.T @ (cube - site)
        hand_yaw = np.arctan2(smat[1, 0], smat[0, 0])
        base = hand_yaw + wrap90(dyaw - cyaw)
        self.plan_place(base, dcube + [0, 0, 0.051], self.off, hand_yaw)
        self.set_phase("transport", t)

    def fail(self, t, why):
        self.retries += 1
        print("retry", self.retries, why, "t=%.2f psi=%.0f dz=%.3f" % (t, np.degrees(self.psi), self.dz))
        self.goal_p = self.ref_p.copy()
        self.set_phase("recover", t)
