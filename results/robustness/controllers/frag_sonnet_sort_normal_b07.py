import numpy as np
import mujoco

CUBE = 0.025
# tuning
Z_HOVER = 0.905      # grasp-site height when moving above cubes
Z_CARRY = 0.935      # height while carrying
Z_GRASP = 0.820      # grasp-site height for picking (table 0.78)
GRASP_DX = 0.003     # grasp point offset from cube centre, along the fingers
TILT = -0.12         # hand pitch: negative keeps the fingertips raised
Z_PLACE_CUBE = 0.822 # cube-center height at release (rests at ~0.811 in bin)
DEBUG = False


def rot_down(psi):
    """Palm-down hand orientation with fingers pointing along heading psi."""
    c, s = np.cos(psi), np.sin(psi)
    ct, st = np.cos(TILT), np.sin(TILT)
    R = np.array([[c, 0.0, -s], [s, 0.0, c], [0.0, -1.0, 0.0]])
    return R @ np.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.target = task["target"]
        self.dest = task["destination"]
        self.bin_xy = np.array(robot.bin_xy[self.dest], dtype=float)
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.adr = np.array(robot.arm_qpos_adr)
        self.dof = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower) + 0.01
        self.hi = np.array(robot.arm_upper) - 0.01
        self.home = np.array(robot.home_arm, dtype=float)
        # rolling the shoulder further inward jams the upper arm against the torso
        self.hi[1] = min(self.hi[1], 0.06)
        names = [self.m.body(i).name for i in range(self.m.nbody)]
        self.arm_bodies = {i for i, n in enumerate(names) if n.startswith("right_") and
                           ("shoulder" in n or "elbow" in n or "wrist" in n or "hand" in n)}
        self.block_bodies = {i for i, n in enumerate(names) if n.startswith("block")}
        self.dt = robot.control_dt

        self.state = None
        self.t_state = 0.0
        self.q_cmd = None
        self.closure = 0.0
        self.ref_p = None
        self.ref_psi = 0.0
        self.speed = 0.0
        self.corr = np.zeros(3)
        self.blocks = {}     # filtered poses
        self.attempts = 0
        self.psi_grasp = 0.0
        self.psi_place = 0.0
        self.grip_rel = np.zeros(3)  # cube position in hand frame
        self.lost_count = 0
        self.post_cache = None
        self.t_arrive = None
        self.failed_psi = []
        self.dx_adapt = 0.0
        self.close_cube = None

    # ------------------------------------------------------------ helpers
    def log(self, *a):
        if DEBUG:
            print(*a)

    def set_state(self, s, t):
        self.log(f"t={t:.2f} -> {s}")
        self.state = s
        self.t_state = t

    def filter_blocks(self, obs):
        for name, b in obs["blocks"].items():
            p = np.array(b["pos"], dtype=float)
            z4 = np.exp(4j * float(b["yaw"]))
            if name not in self.blocks:
                self.blocks[name] = [p, z4]
            else:
                f = self.blocks[name]
                jump = np.linalg.norm(p - f[0])
                a = 1.0 if jump > 0.025 else 0.3
                f[0] = (1 - a) * f[0] + a * p
                f[1] = (1 - a) * f[1] + a * z4

    def bpos(self, name=None):
        return self.blocks[name or self.target][0]

    def byaw(self, name=None):
        return np.angle(self.blocks[name or self.target][1]) / 4.0

    def posture(self, goal, psi):
        """Arm configuration for the current goal, solved from home; guides the redundancy."""
        c = self.post_cache
        if c is None or np.linalg.norm(c[0] - goal) > 0.015 or abs(c[1] - psi) > 0.08:
            q, (ep, _) = self.ik(goal, psi, self.home, 80)
            self.post_cache = (goal.copy(), psi, q if ep < 0.02 else self.home)
        return self.post_cache[2]

    def ik(self, p, psi, q0, iters, post=None, gain=0.03):
        if post is None:
            post = self.home
        m, d = self.m, self.d
        R = rot_down(psi)
        q = q0.copy()
        Jp = np.zeros((3, m.nv))
        Jr = np.zeros((3, m.nv))
        wr = 0.2
        err = (1.0, 1.0)
        for _ in range(iters):
            d.qpos[self.adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            ep = p - d.site_xpos[self.sid]
            C = d.site_xmat[self.sid].reshape(3, 3)
            er = 0.5 * np.cross(C.T, R.T).sum(axis=0)
            ang = np.arccos(np.clip((np.sum(C * R) - 1) / 2, -1, 1))
            err = (np.linalg.norm(ep), ang)
            if err[0] < 5e-4 and ang < 0.005:
                break
            mujoco.mj_jacSite(m, d, Jp, Jr, self.sid)
            J = np.vstack([Jp[:, self.dof], wr * Jr[:, self.dof]])
            e = np.concatenate([ep, wr * er])
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (gain * (post - q))
            n = np.abs(dq).max()
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q, err

    def collides(self, q):
        """Would this arm pose press into the torso, table or a bin?"""
        m, d = self.m, self.d
        d.qpos[self.adr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (c.dist < -0.002 and (a in self.arm_bodies) != (b in self.arm_bodies)
                    and a not in self.block_bodies and b not in self.block_bodies):
                return True
        return False

    def choose_yaw(self, pos, yaw):
        """Pick finger heading aligned with a cube face, reachable and clear of neighbours."""
        others = [self.bpos(n) for n in self.blocks if n != self.target]
        best, best_cost = None, 1e9
        for k in range(-4, 5):
            psi = yaw + k * np.pi / 2
            if not (-1.45 <= psi <= 2.0):
                continue
            x = np.array([np.cos(psi), np.sin(psi)])
            z = np.array([-np.sin(psi), np.cos(psi)])
            cost = 0.0
            # feasibility at grasp and hover poses
            for h in (Z_HOVER, Z_GRASP):
                q, (ep, ea) = self.ik(np.array([pos[0], pos[1], h]), psi, self.home, 80)
                cost += 200 * max(0.0, ep - 0.003) + 10 * max(0.0, ea - 0.03)
                cost += 3.0 * self.collides(q)
            # neighbour clearance: thumb side, fingertips side
            for o in others:
                rel = o[:2] - pos[:2]
                u, v = rel @ x, rel @ z
                for (pu, pv, w, need) in ((-0.052, 0.0, 1.5, 0.055),
                                          (0.050, 0.029, 1.0, 0.050),
                                          (0.050, -0.029, 1.0, 0.050),
                                          (0.095, 0.0, 0.25, 0.055)):
                    dist = np.hypot(u - pu, v - pv)
                    cost += w * 30 * max(0.0, need - dist)
            cost += 0.15 * abs(psi - 0.25)
            # after a failure prefer a different face, so that errors do not repeat
            cost += 0.5 * sum(abs(wrap(psi - f)) < 0.3 for f in self.failed_psi)
            if cost < best_cost:
                best, best_cost = psi, cost
        return best

    def plan(self, cube, t):
        self.psi_grasp = self.choose_yaw(cube, self.byaw())
        self.attempts += 1
        self.set_state("rise", t)

    def choose_place_yaw(self):
        """A heading at which both carrying and lowering into the bin are reachable."""
        pref = float(np.clip(self.psi_grasp, -0.1, 0.4))
        best, best_cost = pref, 1e9
        for psi in (pref, 0.1, 0.35, -0.2, 0.6, -0.45):
            off = rot_down(psi) @ self.grip_rel
            cost = 0.05 * abs(psi - self.psi_grasp)
            for h in (Z_CARRY, Z_PLACE_CUBE - off[2]):
                p = np.array([self.bin_xy[0] - off[0], self.bin_xy[1] - off[1], h])
                q, (ep, ea) = self.ik(p, psi, self.home, 80)
                cost += 200 * max(0.0, ep - 0.003) + 10 * max(0.0, ea - 0.03)
                cost += 3.0 * self.collides(q)
            if cost < best_cost:
                best, best_cost = psi, cost
        return best

    def move(self, goal, psi, vmax, acc=0.8):
        """Advance the Cartesian reference toward goal. Returns remaining distance."""
        d = goal - self.ref_p
        dist = np.linalg.norm(d)
        dpsi = psi - self.ref_psi
        v = min(vmax, np.sqrt(2 * acc * max(dist, 0.0)) + 0.02, self.speed + acc * self.dt)
        self.speed = v
        step = v * self.dt
        if dist <= step:
            self.ref_p = goal.copy()
            left = 0.0
        else:
            self.ref_p = self.ref_p + d * step / dist
            left = dist - step
        ms = 1.6 * self.dt
        self.ref_psi += float(np.clip(dpsi, -ms, ms))
        return left + 0.1 * abs(psi - self.ref_psi)

    def reached(self, goal, obs, tol, t, extra):
        """True once the reference is at goal and the hand has settled there."""
        if np.linalg.norm(goal - self.ref_p) > 0.006:
            self.t_arrive = None
            return False
        if self.t_arrive is None:
            self.t_arrive = t
        err = np.linalg.norm(np.array(obs["grasp_site_pos"]) - goal)
        return err < tol or t - self.t_arrive > extra

    # ------------------------------------------------------------ policy
    def act(self, obs):
        t = float(obs["t"])
        self.filter_blocks(obs)
        site = np.array(obs["grasp_site_pos"], dtype=float)
        mat = np.array(obs["grasp_site_mat"], dtype=float).reshape(3, 3)
        if self.state is None:
            self.q_cmd = np.array(obs["arm_target"], dtype=float)
            self.ref_p = site.copy()
            self.ref_psi = float(np.arctan2(mat[1, 0], mat[0, 0]))
            self.t_arrive = None
            self.set_state("plan", t)

        cube = self.bpos()
        goal = self.ref_p.copy()
        psi = self.ref_psi
        vmax = 0.3
        ts = t - self.t_state

        if self.state == "plan":
            # release and lift straight up, and wait for a moving cube to settle
            goal = np.array([self.ref_p[0], self.ref_p[1], max(self.ref_p[2], Z_HOVER)])
            self.closure = max(0.0, self.closure - 0.08)
            vmax = 0.15
            moving = np.linalg.norm(obs["blocks"][self.target]["linvel"]) > 0.04
            if not (moving and ts < 1.5) and (self.attempts == 0 or self.closure <= 0.0 and self.ref_p[2] >= Z_HOVER - 0.02 or ts > 2.0):
                self.blocks.pop(self.target, None)
                self.filter_blocks(obs)
                cube = self.bpos()
                self.corr[:] = 0.0
                self.plan(cube, t)
                ts = 0.0

        if self.state == "rise":
            # get to safe height before travelling sideways
            goal = np.array([self.ref_p[0], self.ref_p[1], max(self.ref_p[2], Z_HOVER)])
            self.closure = max(0.0, self.closure - 0.08)
            if self.ref_p[2] >= Z_HOVER - 0.005:
                self.set_state("hover", t)
                ts = 0.0
        if self.state == "hover":
            goal = np.array([cube[0], cube[1], Z_HOVER])
            psi = self.psi_grasp
            vmax = 0.4
            self.closure = max(0.0, self.closure - 0.08)
            if self.reached(goal, obs, 0.015, t, 0.5) and abs(psi - self.ref_psi) < 0.03 or ts > 4.0:
                self.set_state("descend", t)
                ts = 0.0

        if self.state == "descend":
            # follow the cube face if it has rotated
            dy = (self.byaw() - self.psi_grasp + np.pi / 4) % (np.pi / 2) - np.pi / 4
            if self.ref_p[2] > 0.85:
                self.psi_grasp += float(np.clip(dy, -0.03, 0.03))
            psi = self.psi_grasp
            xy = self.grasp_xy(cube)
            goal = np.array([xy[0], xy[1], Z_GRASP])
            lateral = np.linalg.norm(site[:2] - xy)
            if lateral > 0.015 and self.ref_p[2] < 0.88 and ts < 2.0:
                # not aligned: hold height until it is
                goal[2] = max(self.ref_p[2], 0.87)
            vmax = 0.2 if self.ref_p[2] > 0.85 else 0.12
            if goal[2] == Z_GRASP and self.reached(goal, obs, 0.006, t, 0.8) or ts > 4.0:
                if np.linalg.norm(site - np.array([xy[0], xy[1], Z_GRASP])) > 0.025 and self.attempts < 3:
                    # something is in the way: come in from another side
                    self.failed_psi.append(self.psi_grasp)
                    self.set_state("plan", t)
                else:
                    self.close_goal = goal.copy()
                    self.close_cube = cube.copy()
                    self.set_state("close", t)
                ts = 0.0

        if self.state == "close":
            goal = self.close_goal
            psi = self.psi_grasp
            vmax = 0.05
            self.closure = min(1.0, self.closure + (0.05 if self.closure < 0.5 else 0.035))
            if self.closure >= 1.0 and ts > 1.3:
                self.lift_goal = np.array([self.ref_p[0], self.ref_p[1], Z_CARRY])
                self.set_state("lift", t)
                ts = 0.0

        if self.state == "lift":
            goal = self.lift_goal
            psi = self.psi_grasp
            vmax = 0.2
            self.closure = 1.0
            if self.reached(goal, obs, 0.02, t, 0.5):
                if cube[2] > 0.86 and np.linalg.norm(cube - site) < 0.06:
                    self.grip_rel = mat.T @ (cube - site)
                    self.psi_place = self.choose_place_yaw()
                    self.lost_count = 0
                    self.set_state("carry", t)
                    ts = 0.0
                else:
                    self.log("grasp failed", cube, site)
                    self.failed_psi.append(self.psi_grasp)
                    # a cube shoved forwards was further out than believed
                    push = cube[:2] - self.close_cube[:2]
                    if push @ np.array([np.cos(self.psi_grasp), np.sin(self.psi_grasp)]) > 0.02:
                        self.dx_adapt = min(self.dx_adapt + 0.008, 0.016)
                    self.set_state("plan", t)

        if self.state in ("carry", "lower"):
            self.closure = 1.0
            rel = mat.T @ (cube - site)
            self.grip_rel = 0.85 * self.grip_rel + 0.15 * rel
            if np.linalg.norm(cube - site) > 0.08:
                self.lost_count += 1
                if self.lost_count >= 3:
                    self.log("lost cube", cube, site)
                    self.set_state("plan", t)
            else:
                self.lost_count = 0

        if self.state == "carry":
            psi = self.psi_place
            off = rot_down(psi) @ self.grip_rel
            goal = np.array([self.bin_xy[0] - off[0], self.bin_xy[1] - off[1], Z_CARRY])
            vmax = 0.3
            aligned = np.linalg.norm(cube[:2] - self.bin_xy) < 0.015
            if (self.reached(goal, obs, 0.015, t, 0.6) or (aligned and ts > 1.0)) and abs(psi - self.ref_psi) < 0.03 or ts > 6.0:
                self.set_state("lower", t)
                ts = 0.0

        if self.state == "lower":
            psi = self.psi_place
            off = rot_down(psi) @ self.grip_rel
            gz = max(Z_PLACE_CUBE - off[2], 0.81)
            goal = np.array([self.bin_xy[0] - off[0], self.bin_xy[1] - off[1], gz])
            err_xy = np.linalg.norm(cube[:2] - self.bin_xy)
            if err_xy > 0.02 and self.ref_p[2] < 0.90:
                goal[2] = max(self.ref_p[2], 0.89)
            vmax = 0.15
            low = cube[2] < Z_PLACE_CUBE + 0.006 and err_xy < 0.02
            if (goal[2] <= gz + 1e-6 and self.reached(goal, obs, 0.008, t, 0.6)) or (low and ts > 0.5) or ts > 4.0:
                self.open_goal = self.ref_p.copy()
                self.set_state("open", t)
                ts = 0.0

        if self.state == "open":
            goal = self.open_goal
            psi = self.psi_place
            self.closure = max(0.0, self.closure - 0.06)
            if self.closure <= 0.0 and ts > 0.9:
                self.retract_goal = np.array([self.ref_p[0], self.ref_p[1], Z_CARRY])
                self.set_state("retract", t)
                ts = 0.0

        if self.state == "retract":
            goal = self.retract_goal
            psi = self.psi_place
            vmax = 0.15
            self.closure = 0.0
            if ts > 2.0:
                in_bin = (np.all(np.abs(cube[:2] - self.bin_xy) < self.r.bin_inner_half_size)
                          and cube[2] < self.r.table_height + self.r.bin_wall_height)
                if not in_bin and cube[2] > 0.77:
                    self.set_state("plan", t)

        self.move(goal, psi, vmax)

        post = self.posture(goal, psi)
        q, (ep, ea) = self.ik(self.ref_p + self.corr, self.ref_psi, self.q_cmd, 8, post, 0.06)
        if (ep > 0.012 or ea > 0.15) and post is not self.home:
            # stuck against a joint limit: head for the known good configuration
            q = post
        else:
            # integral correction of servo sag / model error, only when nearly still
            e = self.ref_p - site
            if self.speed < 0.08 and np.linalg.norm(e) < 0.08:
                # kept very small: a large correction would just chase sensor offsets
                self.corr = np.clip(self.corr + 0.08 * np.clip(e, -0.02, 0.02), -0.004, 0.004)
        dq = np.clip(q - self.q_cmd, -0.078, 0.078)
        self.q_cmd = np.clip(self.q_cmd + dq, self.r.arm_lower, self.r.arm_upper)
        return np.concatenate([self.q_cmd, [self.closure]])

    def grasp_xy(self, cube):
        x = np.array([np.cos(self.psi_grasp), np.sin(self.psi_grasp)])
        return cube[:2] + (GRASP_DX + self.dx_adapt) * x
