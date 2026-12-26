import numpy as np
import mujoco

TABLE = 0.78


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot_from(yaw, tilt):
    """Hand frame: x = fingers (heading yaw, pitched down by tilt), y = out of palm (down)."""
    c, s = np.cos(yaw), np.sin(yaw)
    x = np.array([c * np.cos(tilt), s * np.cos(tilt), -np.sin(tilt)])
    y = np.array([-c * np.sin(tilt), -s * np.sin(tilt), -np.cos(tilt)])
    return np.column_stack([x, y, np.cross(x, y)])


class IK:
    def __init__(self, robot):
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.qadr = np.array(robot.arm_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower) + 0.02
        self.hi = np.array(robot.arm_upper) - 0.02
        self.rest = np.array(robot.home_arm, float)
        self.hi[1] = -0.05  # keep the upper arm out of the torso

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def self_collides(self, q, data):
        """True if the arm at q touches the torso / legs (data is a scratch copy)."""
        data.qpos[self.qadr] = q
        mujoco.mj_forward(self.m, data)
        for k in range(data.ncon):
            c = data.contact[k]
            a = self.m.body(self.m.geom_bodyid[c.geom1]).name
            b = self.m.body(self.m.geom_bodyid[c.geom2]).name
            for u, v in ((a, b), (b, a)):
                if u.startswith("right_") and (v.startswith("torso") or v.startswith("pelvis") or "hip" in v or "waist" in v):
                    return True
        return False

    def solve(self, pos, R, q0, iters=20, null=0.02, rest=None):
        q = np.array(q0, float)
        rest = self.rest if rest is None else rest
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        W = 0.3  # orientation weight (m per rad)
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            eo = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
            e = np.concatenate([ep, W * eo])
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dadr], W * jr[:, self.dadr]])
            A = J @ J.T + 1e-5 * np.eye(6)
            dq = J.T @ np.linalg.solve(A, e)
            N = np.eye(7) - J.T @ np.linalg.solve(A, J)
            dq += N @ (null * (rest - q))
            dq = np.clip(dq, -0.25, 0.25)
            q = np.clip(q + dq, self.lo, self.hi)
        p, Rc = self.fk(q)
        eo = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
        return q, np.linalg.norm(pos - p), np.linalg.norm(eo)


class Controller:
    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.target = task["target"]
        self.dest = task["destination"]
        self.bin = np.array(robot.bin_xy[self.dest], float)
        self.ik = IK(robot)
        self.dt = robot.control_dt
        self.home = np.array(robot.home_arm, float)
        self.q_des = self.home.copy()
        self.integ = np.zeros(7)
        self.q_prev = self.home.copy()
        self.phase = "observe"
        self.t_phase = 0.0
        self.closure = 0.0
        self.cmd_pos = None
        self.cmd_yaw = 0.0
        self.cmd_tilt = 0.0
        self.cube = None  # filtered position
        self.cube_yaw = 0.0
        self.yaw = None
        self.tilt = 0.0
        self.failed = []  # grasps (yaw, tilt) which did not work
        self.bin_yaw = 0.2 if self.dest == "left" else -0.4
        if self.dest == "left":  # comfortable arm posture over each bin
            self.bin_seed = np.array([-0.9, -0.3, 0.7, 0.3, -0.9, 0.6, 0.2])
        else:
            self.bin_seed = np.array([-0.7, -0.45, -0.1, 0.7, -1.2, 0.2, 0.2])
        self.offset = np.zeros(3)  # cube - site while held, in the hand frame

    # ------------------------------------------------------------------ helpers
    def to(self, phase):
        self.phase = phase
        self.t_phase = 0.0

    def update_cube(self, obs, alpha):
        b = obs["blocks"][self.target]
        p = np.array(b["pos"], float)
        yaw = float(b["yaw"])
        if self.cube is None or np.linalg.norm(p - self.cube) > 0.02:
            self.cube = p.copy()
            self.cube_yaw = yaw
        else:
            self.cube += alpha * (p - self.cube)
            d = (yaw - self.cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
            self.cube_yaw += alpha * d

    def grasp_point(self, yaw, tilt):
        R = rot_from(yaw, tilt)
        fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        p = self.cube - 0.006 * fwd
        p[2] = max(self.cube[2], TABLE + 0.025) + 0.010
        return p, R

    def choose_grasp(self, obs):
        """Pick the face pair / tilt which is reachable and clear of the other cubes."""
        others = [np.array(obs["blocks"][c]["pos"], float)[:2] for c in obs["blocks"] if c != self.target]
        best = None
        for k in range(4):
            yaw = wrap(self.cube_yaw + k * np.pi / 2)
            for tilt in (0.0, 0.25):
                p, R = self.grasp_point(yaw, tilt)
                q2, ep2, eo2 = self.ik.solve(p + [0, 0, 0.09], R, self.home, iters=60)
                q, ep, eo = self.ik.solve(p, R, q2, iters=40)
                fwd = np.array([np.cos(yaw), np.sin(yaw)])
                side = np.array([-fwd[1], fwd[0]])
                # places the hand occupies near table height
                pts = [(-0.047, 0.0), (-0.065, 0.0), (0.04, 0.028), (0.04, -0.028), (0.07, 0.025), (0.07, -0.025)]
                clear = 1.0
                for o in others:
                    for a, b in pts:
                        clear = min(clear, np.linalg.norm(self.cube[:2] + a * fwd + b * side - o))
                margin = np.min(np.minimum(q - self.ik.lo, self.ik.hi - q))
                cost = 200 * (ep + ep2) + 8 * (eo + eo2)
                cost += 100 * max(0.0, 0.065 - clear)
                cost += 0.6 * abs(wrap(yaw - 0.5)) + 3.0 * tilt
                cost += 2.0 * max(0.0, 0.15 - margin)
                cost += 0.1 * np.linalg.norm(q - self.home)
                cost += 3.0 * (self.ik.self_collides(q, obs["kin"]) + self.ik.self_collides(q2, obs["kin"]))
                cost += sum(2.0 for y, t in self.failed if abs(wrap(yaw - y)) < 0.3 and t == tilt)
                if best is None or cost < best[0]:
                    best = (cost, yaw, tilt, q2)
        self.yaw, self.tilt = best[1], best[2]
        self.start_joint_move(best[3])

    def start_joint_move(self, goal):
        """Smooth joint-space motion to an IK solution (cannot get lost on the way)."""
        self.q_start = self.q_des.copy()
        self.q_goal = np.array(goal)
        self.duration = max(0.3, 1.5 * np.max(np.abs(self.q_goal - self.q_start)) / 1.4)

    def joint_move(self):
        u = min(1.0, self.t_phase / self.duration)
        self.q_des = self.q_start + u * u * (3 - 2 * u) * (self.q_goal - self.q_start)
        p, R = self.ik.fk(self.q_des)
        self.cmd_pos = p
        self.cmd_yaw = np.arctan2(R[1, 0], R[0, 0])
        self.cmd_tilt = -np.arcsin(np.clip(R[2, 0], -1, 1))
        return u >= 1.0

    def plan_transport(self, obs):
        R = rot_from(self.bin_yaw, 0.0)
        p = np.array([self.bin[0], self.bin[1], 0.945]) - R @ self.offset
        q, _, _ = self.ik.solve(p, R, self.bin_seed, iters=100)
        self.start_joint_move(q)
        self.from_pose = (self.cmd_pos.copy(), self.cmd_yaw, self.cmd_tilt)
        self.goal_pose = (p, self.bin_yaw, 0.0)
        self.duration = max(self.duration, np.linalg.norm(p - self.cmd_pos) / 0.25)

    def carry(self):
        """Straight, level hand path to the bin; the joint path only picks the IK branch."""
        u = min(1.0, self.t_phase / self.duration)
        s = u * u * (3 - 2 * u)
        (p0, y0, t0), (p1, y1, t1) = self.from_pose, self.goal_pose
        q_ref = self.q_start + s * (self.q_goal - self.q_start)
        self.cmd_pos = p0 + s * (p1 - p0)
        self.cmd_yaw = y0 + s * wrap(y1 - y0)
        self.cmd_tilt = t0 + s * (t1 - t0)
        R = rot_from(self.cmd_yaw, self.cmd_tilt)
        q, ep, eo = self.ik.solve(self.cmd_pos, R, q_ref, iters=15, rest=q_ref)
        self.q_des = q if ep < 0.03 else q_ref
        return u >= 1.0

    def place_point(self, obs, cube_z):
        """Site target which puts the held cube over the bin center at height cube_z."""
        site = np.array(obs["grasp_site_pos"], float)
        R = np.array(obs["grasp_site_mat"]).reshape(3, 3)
        raw = np.array(obs["blocks"][self.target]["pos"], float)
        self.offset += 0.15 * (R.T @ (raw - site) - self.offset)
        off = rot_from(self.bin_yaw, 0.0) @ self.offset
        return np.array([self.bin[0], self.bin[1], cube_z]) - off

    def move(self, pos, yaw, tilt, speed, rspeed=2.0):
        d = pos - self.cmd_pos
        n = np.linalg.norm(d)
        step = speed * self.dt
        self.cmd_pos = pos.copy() if n <= step else self.cmd_pos + d * step / n
        dy = wrap(yaw - self.cmd_yaw)
        self.cmd_yaw += np.clip(dy, -rspeed * self.dt, rspeed * self.dt)
        dt_ = tilt - self.cmd_tilt
        self.cmd_tilt += np.clip(dt_, -rspeed * self.dt, rspeed * self.dt)
        return n <= step and abs(dy) <= rspeed * self.dt + 1e-9

    def arrived(self, obs, tol=0.008):
        return np.linalg.norm(np.array(obs["grasp_site_pos"]) - self.cmd_pos) < tol

    # ------------------------------------------------------------------ main
    def act(self, obs):
        self.t_phase += self.dt
        site = np.array(obs["grasp_site_pos"], float)
        qm = np.array(obs["qpos"], float)[:7]
        raw = np.array(obs["blocks"][self.target]["pos"], float)
        if self.cmd_pos is None:
            p, R = self.ik.fk(qm)
            self.cmd_pos = p
            x = R[:, 0]
            self.cmd_yaw = np.arctan2(x[1], x[0])

        ph = self.phase
        h = TABLE + 0.025
        if ph == "observe":
            self.update_cube(obs, 0.3)
            if self.t_phase >= 0.2 - 1e-9:
                self.choose_grasp(obs)
                self.to("above")
        elif ph == "above":
            self.update_cube(obs, 0.2)
            self.closure = 0.0
            if self.joint_move() and (self.arrived(obs, 0.015) or self.t_phase > self.duration + 0.8):
                self.to("descend")
        elif ph == "descend":
            if site[2] > self.cube[2] + 0.045:
                self.update_cube(obs, 0.2)
            p, _ = self.grasp_point(self.yaw, self.tilt)
            done = self.move(p, self.yaw, self.tilt, 0.20)
            if done and (self.arrived(obs, 0.006) and self.t_phase > 0.4 or self.t_phase > 1.8):
                if self.arrived(obs, 0.022):
                    self.to("close")
                else:  # blocked: resting on something
                    self.retry(obs)
        elif ph == "close":
            self.closure = min(1.0, self.closure + self.dt / 0.6)
            if self.t_phase > 0.9:
                self.lift_from = self.cmd_pos.copy()
                self.to("lift")
        elif ph == "lift":
            self.closure = 1.0
            p = self.lift_from.copy()
            p[2] = 0.96
            done = self.move(p, self.cmd_yaw, self.cmd_tilt, 0.25)
            if done and self.arrived(obs, 0.02) or self.t_phase > 2.0:
                if raw[2] > h + 0.06 and np.linalg.norm(raw - site) < 0.06:
                    R = np.array(obs["grasp_site_mat"]).reshape(3, 3)
                    self.offset = R.T @ (raw - site)
                    self.plan_transport(obs)
                    self.to("transport")
                else:
                    self.retry(obs)
        elif ph == "transport":
            self.closure = 1.0
            done = self.carry()
            if np.linalg.norm(raw - site) > 0.08:
                self.retry(obs)
            elif done and (self.arrived(obs, 0.02) or self.t_phase > self.duration + 0.8):
                self.to("lower")
        elif ph == "lower":
            self.closure = 1.0
            p = self.place_point(obs, 0.85)
            done = self.move(p, self.bin_yaw, 0.0, 0.20, 1.5)
            if np.linalg.norm(raw - site) > 0.08:
                self.retry(obs)
            elif done and (self.arrived(obs, 0.012) or self.t_phase > 1.5):
                self.to("open")
        elif ph == "open":
            self.closure = max(0.0, self.closure - self.dt / 0.4)
            if self.t_phase > 0.6:
                self.lift_from = self.cmd_pos.copy()
                self.to("retract")
        elif ph == "retract":
            self.closure = 0.0
            p = self.lift_from.copy()
            p[2] = 0.97
            self.move(p, self.cmd_yaw, self.cmd_tilt, 0.20)
            inside = np.all(np.abs(raw[:2] - self.bin) < self.robot.bin_inner_half_size) and raw[2] < TABLE + 0.06
            if self.t_phase > 2.0 and not inside and np.linalg.norm(obs["blocks"][self.target]["linvel"]) < 0.05:
                self.retry(obs)

        if self.phase == "recover":
            self.closure = max(0.0, self.closure - self.dt / 0.4)
            p = self.lift_from.copy()
            if self.t_phase > 0.3:
                p[2] = max(p[2], 0.95)
                done = self.move(p, self.cmd_yaw, self.cmd_tilt, 0.3)
                if done and self.t_phase > 0.9:
                    self.cube = None
                    self.to("observe")

        # IK and tracking correction
        if self.phase in ("above", "transport"):  # joint-space moves set q_des
            q_new = self.q_des
        else:
            R = rot_from(self.cmd_yaw, self.cmd_tilt)
            q_new, _, _ = self.ik.solve(self.cmd_pos, R, self.q_des, iters=8)
        self.q_des = q_new
        # Servo sag estimate: target and angle come from the same (possibly delayed)
        # instant, so their difference stays meaningful under latency and cannot wind up.
        if np.max(np.abs(np.array(obs["qvel"], float)[:7])) < 0.15:
            err = np.array(obs["arm_target"], float) - qm
            self.integ += 0.1 * (np.clip(err, -0.15, 0.15) - self.integ)
        return np.append(self.q_des + self.integ, self.closure)

    def retry(self, obs):
        print(f"retry at t={obs['t']:.2f} from {self.phase} cube={np.round(obs['blocks'][self.target]['pos'], 3)}")
        if self.phase in ("descend", "lift"):
            self.failed.append((self.yaw, self.tilt))
        self.cube = None
        self.integ[:] = 0.0
        self.lift_from = np.array(obs["grasp_site_pos"], float)
        self.cmd_pos = self.lift_from.copy()
        self.to("recover")
