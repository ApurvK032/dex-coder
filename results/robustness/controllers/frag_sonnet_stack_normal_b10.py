"""Scripted pick-and-stack controller with closed-loop feedback and retries."""
import numpy as np
import mujoco

PI = np.pi


def wrap(a, period=2 * PI):
    return (a + period / 2) % period - period / 2


def top_rot(yaw):
    """Grasp site frame for a palm-down grasp: x = heading, y = down."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def quat2mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


class Controller:
    GRASP_DZ = 0.014      # grasp site above cube centre when picking
    HOVER = 0.085         # height above cube centre before descending
    CARRY_Z = 0.115       # carried cube centre height above table
    PREF_YAW = 0.35

    def __init__(self, robot, task):
        self.r = robot
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.target = task["target"]
        self.dest = task["destination"]
        self.table = robot.table_height
        self.h = robot.block_half_size
        self.dt = robot.control_dt
        self.lo = robot.arm_lower + 0.01
        self.hi = robot.arm_upper - 0.01
        # keeps the upper arm and elbow clear of the torso
        self.hi[1] = -0.15
        self.q_cmd = None
        self.closure = 0.0
        self.blocks = {}
        self.state = "observe"
        self.t_state = 0.0
        self.t = 0.0
        self.traj = None
        self.corr = np.zeros(3)
        self.attempt = 0
        self.landed = 0
        self.grasp_yaw = 0.0
        self.offset = np.zeros(3)   # held cube - grasp site
        self.p_des = None
        self.ref = robot.home_arm.copy()
        self.q_hover = None
        self.R_des = None

    # ---------- kinematics ----------
    def fk(self, q):
        self.d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=15, ref=None, null=0.03):
        q = q0.copy()
        if ref is None:
            ref = self.r.home_arm
        m = self.m
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        lo, hi = self.lo, self.hi
        for _ in range(iters):
            pc, Rc = self.fk(q)
            ep = p - pc
            er = 0.5 * sum(np.cross(Rc[:, k], R[:, k]) for k in range(3))
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 3e-3:
                break
            mujoco.mj_jacSite(m, self.d, jp, jr, self.sid)
            w = 0.25
            J = np.vstack([jp[:, self.r.arm_dof_adr], w * jr[:, self.r.arm_dof_adr]])
            e = np.r_[ep, w * er]
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (null * (ref - q))
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, lo, hi)
        return q

    def ik_cost(self, p, R, q0):
        q = self.ik(p, R, q0, iters=80)
        pc, Rc = self.fk(q)
        ep = np.linalg.norm(p - pc)
        er = np.linalg.norm(0.5 * sum(np.cross(Rc[:, k], R[:, k]) for k in range(3)))
        up = self.r.arm_upper - q
        up[1] = 1.0
        margin = np.min(np.minimum(q - self.r.arm_lower, up))
        cost = 200 * max(ep - 0.002, 0) + 8 * max(er - 0.03, 0) + 1.0 * max(0.25 - margin, 0)
        return cost, q

    # ---------- perception ----------
    def update_blocks(self, obs):
        for name, b in obs["blocks"].items():
            p = np.array(b["pos"], float)
            quat = np.array(b["quat"], float)
            mat = quat2mat(quat / np.linalg.norm(quat))
            # yaw of the most horizontal cube axis (valid for any face up)
            k = int(np.argmin(np.abs(mat[2, :])))
            yaw = np.arctan2(mat[1, k], mat[0, k])
            old = self.blocks.get(name)
            if old is None or np.linalg.norm(old["pos"] - p) > 0.012:
                self.blocks[name] = {"pos": p, "yaw": yaw}
            else:
                old["pos"] = 0.6 * old["pos"] + 0.4 * p
                old["yaw"] = old["yaw"] + 0.4 * wrap(yaw - old["yaw"], PI / 2)

    def is_stacked(self, tol_xy=0.016, tol_z=0.008):
        a = self.blocks[self.target]["pos"]
        b = self.blocks[self.dest]["pos"]
        return np.linalg.norm(a[:2] - b[:2]) < tol_xy and abs(a[2] - b[2] - 2 * self.h) < tol_z

    # ---------- planning ----------
    def clearance_cost(self, pos, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        ex = np.array([c, s])
        ez = np.array([s, -c])      # site z for a top grasp
        cost = 0.0
        # (along fingers, across, radius, weight): parts that come down to cube height
        # (thumb when open; index/middle tips while curling)
        pts = [(-0.048, 0.0, 0.012, 1.5),
               (0.045, 0.028, 0.013, 1.0), (0.045, -0.028, 0.013, 1.0),
               (0.065, 0.028, 0.013, 1.0), (0.065, -0.028, 0.013, 1.0),
               (0.085, 0.028, 0.013, 0.7), (0.085, -0.028, 0.013, 0.7)]
        for name, b in self.blocks.items():
            if name == self.target or b["pos"][2] > self.table + 0.06:
                continue
            cb, sb = np.cos(b["yaw"]), np.sin(b["yaw"])
            worst = 0.0
            for u, w, rad, gain in pts:
                rel = pos[:2] + u * ex + w * ez - b["pos"][:2]
                loc = np.array([cb * rel[0] + sb * rel[1], -sb * rel[0] + cb * rel[1]])
                gap = np.linalg.norm(np.maximum(np.abs(loc) - self.h, 0.0)) - rad
                if gap < 0.012:
                    worst = max(worst, gain * (0.012 - gap) * 100)
            cost += min(worst, 3.0)
        # bin walls are as tall as a cube: keep the curling fingertips off them
        half = self.r.bin_inner_half_size + self.r.bin_wall_thickness
        for centre in self.r.bin_xy.values():
            worst = 0.0
            for u, w, rad, gain in pts:
                rel = pos[:2] + u * ex + w * ez - np.array(centre)
                gap = np.linalg.norm(np.maximum(np.abs(rel) - half, 0.0)) - rad
                if gap < 0.01:
                    worst = max(worst, gain * (0.01 - gap) * 100)
            cost += min(worst, 3.0)
        return cost

    def plan_grasp(self, q_now):
        tb = self.blocks[self.target]
        db = self.blocks[self.dest]
        self.GRASP_DZ = type(self).GRASP_DZ
        p = tb["pos"] + np.array([0, 0, self.GRASP_DZ])
        best = None
        delta = wrap(db["yaw"] - tb["yaw"], PI / 2)
        pp = db["pos"] + np.array([0, 0, 2 * self.h + self.GRASP_DZ])
        above = np.array([pp[0], pp[1], self.table + self.CARRY_Z + 0.008])
        options = []
        for k in range(4):
            # face-aligned headings, plus slightly skewed ones for tight spots
            for skew in (0.0, -0.3, 0.3, -0.45, 0.45):
                yaw = wrap(tb["yaw"] + k * PI / 2 + skew)
                if abs(yaw) > 2.2:
                    continue
                base = self.clearance_cost(p, yaw) + 0.15 * abs(yaw - self.PREF_YAW) + (2.0 if skew > 0 else 3.0) * abs(skew)
                # prefer a different orientation after a failed attempt
                if self.attempt > 0 and abs(wrap(yaw - self.grasp_yaw)) < 0.2:
                    base += 0.25 * min(self.attempt, 2)
                options.append((base, yaw))
        for base, yaw in sorted(options):
            if best is not None and base >= best[0]:
                break
            R = top_rot(yaw)
            c1, q1 = self.ik_cost(p + [0, 0, self.HOVER], R, self.r.home_arm)
            if best is not None and base + 1.5 * c1 >= best[0]:
                continue
            c2, _ = self.ik_cost(p, R, q1)
            cost = base + 1.5 * c1 + 2 * c2
            c_place, place = self.plan_place(yaw, delta, pp, above)
            cost += c_place
            if best is None or cost < best[0]:
                best = (cost, yaw, q1, place)
        self.grasp_yaw = best[1]
        self.q_hover = best[2]
        self.place_yaw, self.q_place = best[3]
        self.planned_dest = db["pos"].copy()
        # near a bin wall or another cube, pick higher so the curling fingertips
        # pass over it; also vary the height after failures
        if self.clearance_cost(p, best[1]) > 0.35 or self.attempt in (2, 4):
            self.GRASP_DZ = 0.024
            self.q_hover = self.ik(tb["pos"] + [0, 0, self.GRASP_DZ + self.HOVER], top_rot(best[1]),
                                   self.r.home_arm, iters=80)

    def plan_place(self, yaw, delta, pp, above):
        best = None
        options = [(yaw + delta + j * PI / 2, 0.0) for j in (-1, 0, 1)] + [(yaw, 0.3)]
        for py, extra in options:
            if abs(py) > 2.0:
                continue
            base = extra + 0.15 * abs(py - yaw) + 0.1 * abs(py - self.PREF_YAW)
            if best is not None and base >= best[0]:
                continue
            c3, q3 = self.ik_cost(above, top_rot(py), self.r.home_arm)
            c4, _ = self.ik_cost(pp, top_rot(py), q3)
            cost = base + 1.0 * c3 + 1.5 * c4
            if best is None or cost < best[0]:
                best = (cost, (py, q3))
        return best

    # ---------- motion ----------
    def start_move(self, p, R, speed=0.3, ang=2.0, min_t=0.2, q_goal=None):
        p0, R0 = self.p_des.copy(), self.R_des.copy()
        q0, q1 = mat2quat(R0), mat2quat(R)
        w = np.zeros(3)
        mujoco.mju_subQuat(w, q1, q0)   # local-frame rotation vector
        dur = max(np.linalg.norm(p - p0) / speed, np.linalg.norm(w) / ang, min_t)
        if q_goal is None:
            q_goal = self.ik(np.array(p, float), R, self.q_cmd, iters=60, ref=self.q_cmd)
        # posture reference keeps the arm on the planned IK branch
        self.ref0, self.ref1 = self.q_cmd.copy(), q_goal.copy()
        dur = max(dur, np.abs(self.ref1 - self.ref0).max() / 1.4)
        self.traj = (p0, np.array(p, float), q0, w, dur, self.t)

    def follow(self):
        """Advance the current trajectory; returns True when finished."""
        if self.traj is None:
            return True
        p0, p1, q0, w, dur, t0 = self.traj
        s = min((self.t - t0 + self.dt) / dur, 1.0)
        s2 = s * s * (3 - 2 * s)
        s2 = 0.5 * s + 0.5 * s2
        self.p_des = p0 + s2 * (p1 - p0)
        q = q0.copy()
        mujoco.mju_quatIntegrate(q, w, s2)
        self.R_des = quat2mat(q)
        self.ref = self.ref0 + s2 * (self.ref1 - self.ref0)
        return s >= 1.0

    def goto(self, state):
        self.state = state
        self.t_state = self.t
        self.traj = None

    # ---------- main ----------
    def act(self, obs):
        self.t = obs["t"]
        q_meas = np.array(obs["qpos"][:7], float)
        if self.q_cmd is None:
            self.q_cmd = np.array(obs["arm_target"], float)
            self.p_des, self.R_des = self.fk(self.q_cmd)
        self.update_blocks(obs)
        site = np.array(obs["grasp_site_pos"], float)
        el = self.t - self.t_state
        tb = self.blocks[self.target]
        db = self.blocks[self.dest]
        use_corr = False

        st = self.state
        if st == "observe":
            if el >= 0.16:
                self.plan_grasp(q_meas)
                p = tb["pos"] + [0, 0, self.GRASP_DZ + self.HOVER]
                p[2] = max(p[2], self.table + self.CARRY_Z)
                self.goto("hover")
                # go up first if the hand is low
                if self.p_des[2] < p[2] - 0.03 and np.linalg.norm(self.p_des[:2] - p[:2]) > 0.05:
                    self.start_move([self.p_des[0], self.p_des[1], p[2]], self.R_des, speed=0.3)
                    self.state = "rise"
                else:
                    self.start_move(p, top_rot(self.grasp_yaw), speed=0.35, q_goal=self.q_hover)
        elif st == "rise":
            if self.follow():
                p = tb["pos"] + [0, 0, self.GRASP_DZ + self.HOVER]
                self.goto("hover")
                self.start_move(p, top_rot(self.grasp_yaw), speed=0.35, q_goal=self.q_hover)
        elif st == "hover":
            done = self.follow()
            use_corr = done
            goal = tb["pos"] + [0, 0, self.GRASP_DZ + self.HOVER]
            if done:
                self.p_des = goal
                err = np.linalg.norm(site - goal)
                if err < 0.008 or el > self.traj[4] + 1.0:
                    self.goto("descend")
                    self.start_move(tb["pos"] + [0, 0, self.GRASP_DZ], top_rot(self.grasp_yaw), speed=0.16)
        elif st == "descend":
            done = self.follow()
            goal = tb["pos"] + [0, 0, self.GRASP_DZ]
            use_corr = True
            if done:
                self.p_des = goal
                err = site - goal
                if (np.linalg.norm(err[:2]) < 0.006 and abs(err[2]) < 0.008) or el > self.traj[4] + 1.0:
                    self.goto("close")
                    self.p_des = goal.copy()
        elif st == "close":
            self.closure = min(1.0, self.closure + self.dt / 0.6)
            if self.closure >= 1.0 and el > 0.85:
                self.goto("lift")
                p = self.p_des.copy()
                p[2] = self.table + self.CARRY_Z + 0.012
                self.start_move(p, self.R_des, speed=0.22)
        elif st == "lift":
            done = self.follow()
            if done and el > self.traj[4] + 0.15:
                if tb["pos"][2] > self.table + 0.065 and np.linalg.norm(tb["pos"] - site) < 0.05:
                    self.offset = tb["pos"] - site
                    if np.linalg.norm(db["pos"][:2] - self.planned_dest[:2]) > 0.02:
                        # the destination was nudged: plan the placement again
                        pp = db["pos"] + np.array([0, 0, 2 * self.h + self.GRASP_DZ])
                        above = np.array([pp[0], pp[1], self.table + self.CARRY_Z + 0.008])
                        _, (self.place_yaw, self.q_place) = self.plan_place(
                            self.grasp_yaw, wrap(db["yaw"] - tb["yaw"], PI / 2), pp, above)
                    # align faces using the cube yaw as actually held
                    aligned = self.grasp_yaw + wrap(db["yaw"] - tb["yaw"], PI / 2)
                    cand = aligned + np.round((self.place_yaw - aligned) / (PI / 2)) * PI / 2
                    if abs(wrap(cand - self.place_yaw)) < 0.6 and abs(cand) < 2.0:
                        self.place_yaw = cand
                    goal = db["pos"] + [0, 0, 2 * self.h] - self.offset
                    goal[2] = self.table + self.CARRY_Z - self.offset[2]
                    self.goto("carry")
                    self.start_move(goal, top_rot(self.place_yaw), speed=0.25, ang=1.5, q_goal=self.q_place)
                else:
                    self.fail()
        elif st in ("carry", "lower"):
            done = self.follow()
            self.offset = 0.7 * self.offset + 0.3 * (tb["pos"] - site)
            if np.linalg.norm(tb["pos"] - site) > 0.06:
                self.fail()
            elif st == "carry":
                goal = db["pos"] + [0, 0, 2 * self.h] - self.offset
                goal[2] = self.table + self.CARRY_Z - self.offset[2]
                use_corr = done
                if done:
                    self.p_des = goal
                    cube_err = np.linalg.norm(tb["pos"][:2] - db["pos"][:2])
                    if cube_err < 0.008 or el > self.traj[4] + 1.0:
                        # refine yaw from the held cube
                        err_yaw = wrap(db["yaw"] - tb["yaw"], PI / 2)
                        if abs(err_yaw) < 0.3:
                            self.place_yaw += err_yaw
                        goal = db["pos"] + [0, 0, 2 * self.h] - self.offset
                        self.goto("lower")
                        self.start_move(goal, top_rot(self.place_yaw), speed=0.1)
            else:
                use_corr = True
                goal = db["pos"] + [0, 0, 2 * self.h - 0.001] - self.offset
                if done:
                    self.p_des = goal
                    err = tb["pos"] - db["pos"] - [0, 0, 2 * self.h]
                    good = np.linalg.norm(err[:2]) < 0.006 and err[2] < 0.003
                    if (good and el > self.traj[4] + 0.15) or el > self.traj[4] + 1.2:
                        self.goto("release")
                        self.p_des = goal.copy()
                # the cube has landed: stop pushing, or friction rolls it onto an edge
                err = tb["pos"] - db["pos"] - [0, 0, 2 * self.h]
                if self.state == "lower" and err[2] < 0.003 and np.linalg.norm(err[:2]) < 0.012:
                    self.landed += 1
                    if self.landed >= 2:
                        self.goto("release")
                        p, _ = self.fk(self.q_cmd)
                        self.p_des = p - self.corr
                else:
                    self.landed = 0
                if err[2] < 0.01:
                    use_corr = False
        elif st == "release":
            self.closure = max(0.0, self.closure - self.dt / 0.6)
            if self.closure <= 0.0 and el > 0.75:
                self.goto("retract")
                p = self.p_des + self.corr
                self.corr = np.zeros(3)
                self.p_des = p
                self.start_move(p + [0, 0, 0.09], self.R_des, speed=0.15)
        elif st == "retract":
            done = self.follow()
            if done and el > self.traj[4] + 0.6:
                if self.is_stacked(0.02, 0.01):
                    self.goto("done")
                else:
                    self.fail()
        elif st == "done":
            self.closure = 0.0
            if el > 1.5 and not self.is_stacked(0.02, 0.01):
                self.fail()
        elif st == "recover":
            self.closure = max(0.0, self.closure - self.dt / 0.4)
            if self.closure <= 0.0:
                if self.traj is None:
                    p = self.p_des.copy()
                    p[2] = max(p[2], self.table + self.CARRY_Z)
                    self.start_move(p, self.R_des, speed=0.2)
                elif self.follow():
                    if self.is_stacked(0.016, 0.008):
                        self.goto("done")
                    else:
                        self.goto("observe")

        # slow integral correction of tracking error
        if use_corr:
            self.corr = np.clip(self.corr + 0.08 * (self.p_des - site), -0.025, 0.025)
        elif st not in ("close", "release", "lift", "lower", "carry", "descend"):
            self.corr *= 0.9

        q = self.ik(self.p_des + self.corr, self.R_des, self.q_cmd, ref=self.ref, null=0.06)
        dq = np.clip(q - self.q_cmd, -0.079, 0.079)
        self.q_cmd = self.q_cmd + dq
        return np.r_[self.q_cmd, self.closure]

    def fail(self):
        print("fail in", self.state, "t=%.2f" % self.t,
              "tgt", self.blocks[self.target]["pos"].round(3),
              "dst", self.blocks[self.dest]["pos"].round(3))
        self.attempt += 1
        self.goto("recover")
        self.p_des = self.p_des + self.corr
        self.corr = np.zeros(3)
