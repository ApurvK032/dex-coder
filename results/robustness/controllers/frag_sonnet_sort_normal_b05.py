"""Pick-and-place controller for the right arm of a fixed G1 with a Dex3 hand.

Top-down grasp (palm down, fingers along a cube face normal), Cartesian
reference tracked with damped-least-squares IK, joint-space integral action
against servo sag, closed-loop placement using the observed cube-in-hand
offset, and retries whenever a grasp or a placement fails. The grasp
orientation is chosen to be reachable, clear of the torso, and to keep the
closing fingers away from the other cubes and the bin walls.
"""
import numpy as np
import mujoco

SEEDS = [
    None,  # home
    np.array([0.33, -0.30, -0.40, -0.10, -1.23, -0.78, -0.07]),
    np.array([0.12, -0.73, -0.19, -0.37, -0.72, -0.26, 0.30]),
    np.array([-0.72, -0.05, -0.02, 0.35, -1.46, -0.15, 0.35]),
    np.array([-0.19, -0.84, -0.20, 0.92, -1.31, -0.99, -0.63]),
]
ROLL_MAX = -0.03      # keep the elbow out, clear of the torso
GRASP_DZ = 0.008      # grasp site height above cube centre
YAW_OFF = 0.26        # rad, fallback grasp yaw offset from the cube faces
BIN_DZ = 0.015        # same, when the fingers reach over a bin wall
GRASP_DX = -0.004     # grasp site offset along finger axis from cube centre
TRAVEL_Z = 0.925      # site height while carrying (cube clears bin walls)
PRE_Z = 0.915         # site height before descending on a cube
CLOSE_TIME = 0.7      # s for closure 0 -> 1
RELEASE_DZ = 0.072    # site height above table at release


def R_palm_down(yaw):
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, z])


def rot_err(R, Rd):
    return 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1])
                  + np.cross(R[:, 2], Rd[:, 2]))


def face_yaw(quat):
    """Yaw of one of the cube's horizontal face normals (others are +-90 deg)."""
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(quat, float) / np.linalg.norm(quat))
    R = m.reshape(3, 3)
    up = int(np.argmax(np.abs(R[2, :])))
    i = (up + 1) % 3
    return np.arctan2(R[1, i], R[0, i])


class Controller:
    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = self.m.qpos0
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, robot.grasp_site)
        self.qa = np.array(robot.arm_qpos_adr)
        self.da = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower) + 0.01
        self.hi = np.array(robot.arm_upper) - 0.01
        self.cmd_hi = np.array(robot.arm_upper, float)
        self.cmd_hi[1] = min(self.cmd_hi[1], 0.06)
        self.hi[1] = min(self.hi[1], ROLL_MAX)
        self.home = np.array(robot.home_arm, float)
        self.jp = np.zeros((3, self.m.nv))
        self.jr = np.zeros((3, self.m.nv))
        self.target = task["target"]
        self.dest = np.array(robot.bin_xy[task["destination"]], float)
        self.h = robot.table_height
        self.dt = robot.control_dt

        self.state = "start"
        self.t_state = 0.0
        self.q_ref = self.home.copy()
        self.q_null = self.home.copy()
        self.integ = np.zeros(7)
        self.closure = 0.0
        self.p_ref = None
        self.yaw_ref = 0.0
        self.blk = None              # filtered target position
        self.offset = np.zeros(3)    # cube centre minus grasp site while held
        self.attempts = 0
        self.grasp_yaw = 0.0
        self.grasp_dz = GRASP_DZ
        self.tried = []              # grasp yaws used so far
        self.place_yaw = 0.0
        self.lift_xy = np.zeros(2)
        self.up_xy = np.zeros(2)
        self.lost_count = 0

    # ---------------- kinematics ----------------
    def fk(self, q):
        self.d.qpos[self.qa] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return (self.d.site_xpos[self.sid].copy(),
                self.d.site_xmat[self.sid].reshape(3, 3).copy())

    def ik(self, p, Rd, q0, qnull, iters, wr=0.25, knull=0.05):
        q = q0.copy()
        for _ in range(iters):
            x, R = self.fk(q)
            e = np.concatenate([p - x, wr * rot_err(R, Rd)])
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
            J = np.vstack([self.jp[:, self.da], wr * self.jr[:, self.da]])
            Jp = np.linalg.solve(J @ J.T + 2e-4 * np.eye(6), J).T
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (knull * (qnull - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
            if np.abs(dq).max() < 2e-4:
                break
        x, R = self.fk(q)
        return q, np.linalg.norm(p - x), np.linalg.norm(rot_err(R, Rd))

    def solve_goal(self, p, yaw):
        """Best of several IK starts: (cost, q, position error, rotation error)."""
        Rd = R_palm_down(yaw)
        best = None
        for s in [self.q_ref] + SEEDS:
            s = self.home if s is None else s
            q, ep, er = self.ik(p, Rd, np.clip(s, self.lo, self.hi), self.home, 60, knull=0.02)
            cost = ep + 0.05 * er + 0.002 * np.linalg.norm(q - self.q_ref)
            if best is None or cost < best[0]:
                best = (cost, q, ep, er)
        return best

    # ---------------- grasp selection ----------------
    def torso_hit(self, obs, q):
        """True if the arm in pose q would touch the robot's own body."""
        self.d.qpos[:] = obs["kin"].qpos
        self.d.qpos[self.qa] = q
        mujoco.mj_forward(self.m, self.d)
        for k in range(self.d.ncon):
            c = self.d.contact[k]
            names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY,
                                       self.m.geom_bodyid[g]) or "" for g in (c.geom1, c.geom2)]
            arm = [n.startswith("right_") and any(s in n for s in ("shoulder", "elbow", "wrist", "hand"))
                   for n in names]
            body = [n in ("torso_link", "pelvis", "waist_yaw_link", "waist_roll_link") for n in names]
            if (arm[0] and body[1]) or (arm[1] and body[0]):
                return True
        return False

    def sweep_penalty(self, obs, pos, yaw):
        """How much the closing hand would run into other cubes and into bins."""
        x = np.array([np.cos(yaw), np.sin(yaw)])
        z = np.array([-np.sin(yaw), np.cos(yaw)])
        cube_pen = 0.0
        for c, b in obs["blocks"].items():
            o = np.array(b["pos"])
            if c == self.target or o[2] < self.h - 0.02:
                continue
            xh, zh = (o[:2] - pos[:2]) @ x, (o[:2] - pos[:2]) @ z
            # finger sweep and thumb rectangles in the hand frame
            for x0, x1, w in ((0.02, 0.085, 0.042), (-0.062, -0.03, 0.015)):
                dist = np.hypot(max(x0 - xh, 0, xh - x1), max(abs(zh) - w, 0))
                cube_pen += max(0.0, 0.04 - dist)
        bin_pen = 0.0
        for centre in self.robot.bin_xy.values():
            for xh in (0.05, 0.08):
                for zh in (-0.04, 0.04):
                    d = 0.064 - np.abs(pos[:2] + xh * x + zh * z - np.array(centre))
                    bin_pen = max(bin_pen, d.min())
        return cube_pen, bin_pen

    def rate_grasp(self, obs, pos, yaw, extra):
        """(cost, yaw, height offset) of grasping the cube at pos with this yaw."""
        cube_pen, bin_pen = self.sweep_penalty(obs, pos, yaw)
        # fingers over a bin wall: first try a bit higher so they pass above it
        dz = BIN_DZ if bin_pen > 0 and not self.tried else GRASP_DZ
        p = np.array([pos[0], pos[1], pos[2] + dz])
        p[:2] += GRASP_DX * np.array([np.cos(yaw), np.sin(yaw)])
        _, q0, ep, er = self.solve_goal(p, yaw)
        _, q1, ep1, er1 = self.solve_goal(np.array([p[0], p[1], PRE_Z]), yaw)
        cost = (30 * ep + 2 * er + 10 * ep1 + 0.5 * er1 + 25 * cube_pen + 8 * bin_pen
                + 0.15 * abs(yaw - 0.35) + extra)
        if self.torso_hit(obs, q0) or self.torso_hit(obs, q1):
            cost += 0.8
        # prefer a different orientation after a failed attempt
        cost += 0.25 * sum(abs(yaw - f) < 0.2 for f in self.tried)
        return cost, yaw, dz

    def choose_grasp(self, obs):
        pos = self.blk
        base = face_yaw(obs["blocks"][self.target]["quat"])
        cands = []
        for off, extra in ((0.0, 0.0), (-YAW_OFF, 0.12), (YAW_OFF, 0.12)):
            # grasps tilted to the faces only if no aligned one is comfortable
            if off and min(c[0] for c in cands) < 0.25:
                break
            for k in range(-4, 5):
                yaw = base + off + k * np.pi / 2
                yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
                if not (np.radians(-60) <= yaw <= np.radians(100)):
                    continue
                if any(abs(yaw - c[1]) < 0.01 for c in cands):
                    continue
                cands.append(self.rate_grasp(obs, pos, yaw, extra))
        cands.sort()
        _, yaw, self.grasp_dz = cands[0]
        self.tried.append(yaw)
        return yaw

    # ---------------- helpers ----------------
    def set_state(self, s, t):
        self.state = s
        self.t_state = t
        self.lost_count = 0

    def move_ref(self, p_goal, yaw_goal, speed, yaw_speed):
        d = p_goal - self.p_ref
        n = np.linalg.norm(d)
        step = min(speed * self.dt, max(0.15 * n, 0.003))   # ease in at the end
        self.p_ref = self.p_ref + d * step / n if n > step else p_goal.copy()
        self.yaw_ref += np.clip(yaw_goal - self.yaw_ref, -yaw_speed * self.dt,
                                yaw_speed * self.dt)

    def grasp_point(self):
        p = np.array([self.blk[0], self.blk[1],
                      np.clip(self.blk[2], self.h + 0.022, self.h + 0.09) + self.grasp_dz])
        p[:2] += GRASP_DX * np.array([np.cos(self.grasp_yaw), np.sin(self.grasp_yaw)])
        return p

    def in_bin(self, p):
        return (np.all(np.abs(p[:2] - self.dest) < self.robot.bin_inner_half_size)
                and p[2] < self.h + self.robot.bin_wall_height)

    # ---------------- main ----------------
    def act(self, obs):
        t = obs["t"]
        q_meas = np.array(obs["qpos"][:7], float)
        site = np.array(obs["grasp_site_pos"], float)
        b = obs["blocks"][self.target]
        bpos = np.array(b["pos"], float)
        bvel = np.linalg.norm(b["linvel"])
        # low-pass the cube position, but follow real motion immediately
        if self.blk is None or np.linalg.norm(bpos - self.blk) > 0.025:
            self.blk = bpos.copy()
        else:
            self.blk = 0.75 * self.blk + 0.25 * bpos

        if self.p_ref is None:
            self.p_ref, R = self.fk(self.q_ref)
            self.yaw_ref = np.arctan2(R[1, 0], R[0, 0])

        st = self.state
        el = t - self.t_state
        speed, yaw_speed = 0.3, 2.0
        p_goal, yaw_goal = self.p_ref.copy(), self.yaw_ref

        if st == "start":
            self.grasp_yaw = self.choose_grasp(obs)
            gp = self.grasp_point()
            self.q_null = self.solve_goal(np.array([gp[0], gp[1], PRE_Z]), self.grasp_yaw)[1]
            self.attempts += 1
            self.set_state("rise", t)

        elif st == "rise":
            # get above everything before travelling sideways
            p_goal = np.array([self.p_ref[0], self.p_ref[1], max(self.p_ref[2], PRE_Z)])
            self.closure = max(0.0, self.closure - 0.08)
            if self.p_ref[2] >= PRE_Z - 0.005:
                self.set_state("approach", t)

        elif st == "approach":
            gp = self.grasp_point()
            p_goal = np.array([gp[0], gp[1], PRE_Z])
            yaw_goal = self.grasp_yaw
            self.closure = max(0.0, self.closure - 0.08)
            if np.linalg.norm(self.p_ref - p_goal) < 0.005 and abs(self.yaw_ref - yaw_goal) < 0.05:
                track = np.linalg.norm(self.fk(q_meas)[0] - self.p_ref)
                if track < 0.015 or el > 3.0:
                    self.q_null = self.solve_goal(gp, self.grasp_yaw)[1]
                    self.set_state("descend", t)

        elif st == "descend":
            p_goal = self.grasp_point()
            yaw_goal = self.grasp_yaw
            speed = 0.15
            self.closure = 0.0
            err = np.linalg.norm(site - p_goal)
            if np.linalg.norm(self.p_ref - p_goal) < 0.006 and (err < 0.007 or el > 2.2):
                if err > 0.03 and self.attempts < 3:
                    self.set_state("start", t)     # blocked: try another way
                else:
                    self.set_state("close", t)
            elif el > 4.0:
                self.set_state("close", t)

        elif st == "close":
            self.closure = min(1.0, self.closure + self.dt / CLOSE_TIME)
            if el > CLOSE_TIME + 0.3:
                self.lift_xy = self.p_ref[:2].copy()
                self.set_state("lift", t)

        elif st == "lift":
            p_goal = np.array([self.lift_xy[0], self.lift_xy[1], TRAVEL_Z])
            speed = 0.18
            self.closure = 1.0
            if self.p_ref[2] > TRAVEL_Z - 0.005 and el > 0.4:
                held = bpos[2] > self.h + 0.06 and np.linalg.norm(bpos - site) < 0.055
                if held:
                    self.offset = bpos - site
                    self.place_yaw = np.radians(20 if self.task["destination"] == "left" else -12)
                    g = np.array([self.dest[0], self.dest[1], self.h + RELEASE_DZ])
                    self.q_null = self.solve_goal(g, self.place_yaw)[1]
                    self.set_state("carry", t)
                elif el > 1.2:
                    self.set_state("start", t)

        elif st in ("carry", "lower"):
            self.closure = 1.0
            self.offset = 0.9 * self.offset + 0.1 * (bpos - site)
            aim = self.dest - self.offset[:2]
            herr = np.linalg.norm(site[:2] + self.offset[:2] - self.dest)
            yaw_goal = self.place_yaw
            if st == "carry":
                p_goal = np.array([aim[0], aim[1], TRAVEL_Z])
                speed, yaw_speed = 0.28, 1.2
                if np.linalg.norm(self.p_ref - p_goal) < 0.008 and (herr < 0.02 or el > 3.0):
                    self.set_state("lower", t)
            else:
                p_goal = np.array([aim[0], aim[1], self.h + RELEASE_DZ])
                speed = 0.12
                zerr = site[2] - (self.h + RELEASE_DZ)
                if (np.linalg.norm(self.p_ref - p_goal) < 0.008
                        and ((herr < 0.012 and zerr < 0.008) or el > 2.0)):
                    self.up_xy = self.p_ref[:2].copy()
                    self.set_state("open", t)
            # dropped on the way? (require several readings: sensing may be noisy)
            if np.linalg.norm(bpos - site) > 0.075:
                self.lost_count += 1
                if self.lost_count >= 4 and not self.in_bin(bpos):
                    self.set_state("start", t)
            else:
                self.lost_count = 0

        elif st == "open":
            self.closure = max(0.0, self.closure - self.dt / 0.6)
            if el > 0.8:
                self.up_xy = self.p_ref[:2].copy()
                self.set_state("retreat", t)

        elif st == "retreat":
            self.closure = 0.0
            p_goal = np.array([self.up_xy[0], self.up_xy[1], TRAVEL_Z])
            speed = 0.15
            if el > 2.0 and bvel < 0.03 and not self.in_bin(bpos) and bpos[2] > self.h - 0.02:
                self.set_state("start", t)

        # --- reference motion and IK ---
        self.move_ref(p_goal, yaw_goal, speed, yaw_speed)
        q_prev = self.q_ref
        q_new = self.ik(self.p_ref, R_palm_down(self.yaw_ref), q_prev, self.q_null, 12, knull=0.03)[0]
        self.q_ref = q_prev + np.clip(q_new - q_prev, -0.07, 0.07)

        # integral action against gravity sag / friction (only when nearly still)
        if np.abs(self.q_ref - q_prev).max() < 0.025:
            self.integ = np.clip(self.integ + 0.08 * (self.q_ref - q_meas), -0.15, 0.15)
        cmd = np.clip(self.q_ref + self.integ, self.lo - 0.01, self.cmd_hi)
        return np.concatenate([cmd, [self.closure]])
