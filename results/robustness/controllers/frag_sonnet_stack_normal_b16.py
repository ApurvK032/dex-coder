
import numpy as np
import mujoco

DT = 0.04
DOWN = np.array([0.0, 0.0, -1.0])
APPROACH = 0.095                    # height of the pre-grasp pose above the grasp pose
ROLLS = (0.0, 0.35)                 # palm roll about the finger axis
PRE_CLOSURES = (0.32, 0.38, 0.43)   # pre-grasp finger curl; more curl = fingers reach less far
GRASP_UP = 0.008    # grasp site height above the cube center
GRASP_FWD = 0.004   # grasp site shift toward the fingers


def rot(th, roll=0.0):
    """Grasp-site frame: x (thumb->fingers) horizontal at yaw th, y (out of palm) down,
    optionally rolled about x (which keeps the thumb-finger grasp axis level)."""
    x = np.array([np.cos(th), np.sin(th), 0.0])
    z = np.cross(x, DOWN)
    c, s = np.cos(roll), np.sin(roll)
    return np.column_stack([x, c * DOWN + s * z, c * z - s * DOWN])


def wrap(a, period=2 * np.pi):
    return (a + period / 2) % period - period / 2


def yaw_of(quat):
    """Yaw of a cube modulo 90 deg, whichever face is up."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float) / np.linalg.norm(quat))
    R = R.reshape(3, 3)
    i = int(np.argmax(np.hypot(R[0], R[1])))
    return float(np.arctan2(R[1, i], R[0, i]))


def smooth(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.adr = np.array(robot.arm_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower) + 0.01
        self.hi = np.array(robot.arm_upper) - 0.01
        self.hi[1] = min(self.hi[1], 0.04)  # beyond this the elbow presses into the torso
        self.home = np.array(robot.home_arm, float)
        self.torso = {self.m.body(n).id for n in ("torso_link", "waist_yaw_link", "waist_roll_link", "pelvis")}
        self.target = task["target"]
        self.dest = task["destination"]
        self.table = robot.table_height
        self.q_des = self.home.copy()
        self.q_prev_des = self.home.copy()
        self.bias = np.zeros(7)
        self.closure = PRE_CLOSURES[0]
        self.freeze = False
        self.p_cmd = None
        self.th_cmd = None
        self.roll = 0.0
        self.est = {}
        self.obs = None
        self.rng = np.random.default_rng(0)
        self.gen = None
        self.attempt = 0
        self.failed = []
        self.idled = False
        for name in ("torso_link", "waist_yaw_link", "waist_roll_link", "pelvis"):
            body = self.m.body(name)
            for g in range(int(body.geomadr[0]), int(body.geomadr[0] + body.geomnum[0])):
                if self.m.geom_contype[g]:
                    self.m.geom_margin[g] = 0.006
        self.finger_pts = {c: self.hand_points(c, ("right_hand_index", "right_hand_middle")) for c in PRE_CLOSURES}
        self.thumb_pts = self.hand_points(0.0, ("right_hand_thumb",))

    def hand_points(self, c, prefixes):
        """Hand surface points in the grasp-site frame at finger closure c."""
        f, t = min(c / 0.5, 1.0), max((c - 0.5) / 0.5, 0.0)
        hq = [0.0, 0.25 - 0.75 * t, -0.4 * t, 1.5 * f, 0.4 * f, 1.5 * f, 0.4 * f]
        self.d.qpos[np.array(self.r.hand_qpos_adr)] = hq
        self.d.qpos[self.adr] = self.home
        mujoco.mj_kinematics(self.m, self.d)
        p, R = self.d.site_xpos[self.sid], self.d.site_xmat[self.sid].reshape(3, 3)
        out = []
        for g in range(self.m.ngeom):
            if not self.m.body(self.m.geom_bodyid[g]).name.startswith(prefixes) or not self.m.geom_contype[g]:
                continue
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                i = self.m.geom_dataid[g]
                a, n = self.m.mesh_vertadr[i], self.m.mesh_vertnum[i]
                V = np.array(self.m.mesh_vert[a:a + n])
            else:
                h = self.m.geom_size[g]
                V = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * h
            W = V @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
            out.append((W - p) @ R)
        return np.vstack(out)

    def clearance(self, pts, g, th, roll):
        """Smallest signed distance of hand points (grasp at g) to the table, bins and other cubes."""
        W = g + pts @ rot(th, roll).T
        boxes = []
        half = self.r.bin_inner_half_size + 2 * self.r.bin_wall_thickness
        for b in self.r.bin_xy.values():
            boxes.append((np.array([b[0], b[1], self.table]), np.array([half, half, self.r.bin_wall_height]), 0.0))
        for n in self.est:
            if n != self.target:
                boxes.append((self.pos(n), np.array([0.027, 0.027, 0.025]), self.est[n][1]))
        best = float(W[:, 2].min() - self.table) + 0.004
        for c, h, yaw in boxes:
            cs, sn = np.cos(yaw), np.sin(yaw)
            q = np.abs((W - c) @ np.array([[cs, -sn, 0], [sn, cs, 0], [0, 0, 1.0]])) - h
            sd = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)
            best = min(best, float(sd.min()))
        return best

    # ------------------------------------------------------------ kinematics
    def fk(self, q):
        self.d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, th, q0, iters=12, roll=None):
        R = rot(th, self.roll if roll is None else roll)
        q = np.array(q0, float)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        w = 0.25
        for _ in range(iters):
            pos, cur = self.fk(q)
            er = 0.5 * sum(np.cross(cur[:, i], R[:, i]) for i in range(3))
            e = np.r_[p - pos, er * w]
            if np.abs(e).max() < 2e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dadr], jr[:, self.dadr] * w])
            Jp = J.T @ np.linalg.inv(J @ J.T + 2e-5 * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.03 * (self.home - q))
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.lo, self.hi)
        pos, cur = self.fk(q)
        er = 0.5 * sum(np.cross(cur[:, i], R[:, i]) for i in range(3))
        return q, float(np.linalg.norm(p - pos)), float(np.linalg.norm(er))

    def solve(self, p, th, seeds, roll=None):
        """Full IK with restarts. Returns (cost, q)."""
        best = None
        tries = list(seeds) + [self.home]
        for k in range(len(tries) + 1):
            if k < len(tries):
                q0 = tries[k]
            else:
                q0 = np.clip(self.home + self.rng.normal(0, 0.5, 7), self.lo, self.hi)
            q, ep, er = self.ik(p, th, q0, iters=80, roll=roll)
            hit = self.hits_torso(q)
            cost = ep + 0.05 * er + (0.05 if hit else 0.0)
            if best is None or cost < best[0]:
                best = (cost, q)
            if ep < 0.002 and er < 0.03 and not hit:
                break
        return best

    def hits_torso(self, q):
        self.fk(q)
        mujoco.mj_collision(self.m, self.d)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            a, b = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if c.dist < 0.004 and (a in self.torso) != (b in self.torso):
                other = b if a in self.torso else a
                if self.m.body(other).name.startswith(("right_shoulder", "right_elbow", "right_wrist", "right_hand")):
                    return True
        return False

    # ------------------------------------------------------------ sensing
    def update(self, obs):
        self.obs = obs
        for name, b in obs["blocks"].items():
            p = np.array(b["pos"], float)
            y = yaw_of(b["quat"])
            if name not in self.est or np.linalg.norm(p - self.est[name][0]) > 0.025:
                self.est[name] = [p, y]
            else:
                e = self.est[name]
                e[0] = e[0] + 0.3 * (p - e[0])
                e[1] = e[1] + 0.3 * wrap(y - e[1], np.pi / 2)

    def pos(self, name):
        return self.est[name][0].copy()

    def qmeas(self):
        return np.array(self.obs["qpos"][:7], float)

    def held_offset(self):
        """Target cube position relative to the grasp site, in the site frame (measured)."""
        R = np.array(self.obs["grasp_site_mat"]).reshape(3, 3)
        return R.T @ (self.pos(self.target) - np.array(self.obs["grasp_site_pos"]))

    def holding(self):
        return np.linalg.norm(self.pos(self.target) - np.array(self.obs["grasp_site_pos"])) < 0.05

    def stacked(self, xy_tol=0.017):
        a, b = self.pos(self.target), self.pos(self.dest)
        return np.linalg.norm(a[:2] - b[:2]) < xy_tol and abs(a[2] - b[2] - 0.05) < 0.012

    # ------------------------------------------------------------ output
    def action(self):
        step = np.abs(self.q_des - self.q_prev_des).max()
        self.q_prev_des = self.q_des.copy()
        err = self.q_des - self.qmeas()
        gain = 0.12 if step < 0.008 else (0.04 if step < 0.025 else 0.0)
        err = np.where(np.abs(err) < 0.15, err, 0.0)
        if not self.freeze:
            self.bias = np.clip(self.bias + gain * err, -0.2, 0.2)
        return np.r_[self.q_des + self.bias, self.closure]

    def act(self, obs):
        self.update(obs)
        if self.gen is None:
            self.gen = self.plan()
        try:
            next(self.gen)
        except StopIteration:
            self.gen = self.plan()
            next(self.gen)
        return self.action()

    # ------------------------------------------------------------ motion primitives
    def wait(self, t):
        for _ in range(int(round(t / DT))):
            yield

    def move_joint(self, q_goal, speed=1.3):
        q0 = self.q_des.copy()
        dist = np.abs(q_goal - q0).max()
        n = max(8, int(np.ceil(1.875 * dist / speed / DT)))
        for k in range(1, n + 1):
            self.q_des = q0 + smooth(k / n) * (q_goal - q0)
            yield

    def move_cart(self, p_goal, th_goal, speed=0.25, min_t=0.3):
        p0, th0 = self.p_cmd.copy(), self.th_cmd
        dth = wrap(th_goal - th0)
        T = max(min_t, 1.6 * np.linalg.norm(p_goal - p0) / speed, 1.6 * abs(dth) / 1.8)
        n = int(np.ceil(T / DT))
        for k in range(1, n + 1):
            s = smooth(k / n)
            self.p_cmd = p0 + s * (p_goal - p0)
            self.th_cmd = th0 + s * dth
            self.q_des = self.ik(self.p_cmd, self.th_cmd, self.q_des)[0]
            yield

    # ------------------------------------------------------------ planning
    def choose_grasp(self):
        p = self.pos(self.target)
        dst = self.pos(self.dest)
        yaw = self.est[self.target][1]
        cands = []
        for k in range(4):
            th = wrap(yaw + k * np.pi / 2)
            if abs(th - 0.1) > 2.15:
                continue
            x = np.array([np.cos(th), np.sin(th)])
            for roll in ROLLS:
                # the grasp may be shifted sideways a little to get a finger past a neighbor
                best_pen, best_pre, best_lat = 1e9, PRE_CLOSURES[0], 0.0
                for lat in (0.0, -0.012, 0.012):
                    shift = GRASP_FWD * np.r_[x, 0] + lat * np.array([-x[1], x[0], 0])
                    g = p + np.array([0, 0, GRASP_UP]) + shift
                    thumb = min(self.clearance(self.thumb_pts, g, th, roll), 0.012)
                    for pre, pts in self.finger_pts.items():
                        clear = min(thumb, self.clearance(pts, g, th, roll), 0.012)
                        pen = (-6 * clear / 0.012 + (15 if clear < 0.003 else 0) + (3 if clear < -0.004 else 0)
                               + 10 * (pre - PRE_CLOSURES[0]) + 60 * abs(lat))
                        if pen < best_pen:
                            best_pen, best_pre, best_lat = pen, pre, lat
                shift = GRASP_FWD * np.r_[x, 0] + best_lat * np.array([-x[1], x[0], 0])
                g = p + np.array([0, 0, GRASP_UP]) + shift
                # avoid repeating a grasp that already failed on this cube pose
                for q_th, q_roll, q_p in self.failed:
                    if np.linalg.norm(q_p - p) < 0.02 and abs(wrap(q_th - th)) < 0.3 and q_roll == roll:
                        best_pen += 2.5
                c_lo, q_lo = self.solve(g, th, [self.q_des], roll)
                c_hi, q_hi = self.solve(g + [0, 0, APPROACH], th, [q_lo], roll)
                c_dst = 1.0
                if c_lo < 0.01:
                    goal = np.array([dst[0], dst[1], dst[2] + 0.06])  # final placing height
                    for dth in (0.0, -0.5, 0.5, -1.0, 1.0):
                        c, _ = self.solve(goal, wrap(th + dth), [q_hi], roll)
                        c_dst = min(c_dst, c + 0.0005 * abs(dth))
                        if c_dst < 0.003:
                            break
                margin = np.min(np.minimum(q_lo - self.lo, self.hi - q_lo))
                score = best_pen
                for c, w in ((c_lo, 1.0), (c_hi, 0.5), (min(c_dst, 0.05), 0.7)):
                    score += w * (400 * max(c - 0.0015, 0) + (20 if c > 0.006 else 0))
                score += 0.25 * abs(th - 0.15) - 0.5 * min(margin, 0.2) + 0.6 * abs(roll)
                # after repeated failures, explore other options
                score += (0.0 if self.attempt < 2 else 1.5 * self.rng.random())
                cands.append((score, th, roll, q_hi, best_pre, shift + [0, 0, GRASP_UP]))
        cands.sort(key=lambda c: c[0])
        best = cands[0]
        self.failed.append((best[1], best[2], p))
        return best

    def plan(self):
        # already stacked: keep out of the way
        if self.stacked() and not self.holding() and not self.idled:
            self.closure = 0.0
            if self.p_cmd is not None and self.p_cmd[2] < 0.93:
                yield from self.move_cart(np.array([self.p_cmd[0], self.p_cmd[1], 0.95]), self.th_cmd)
            yield from self.wait(1.2)
            # a real success would have ended the episode by now: the estimate is off, so redo it
            self.idled = True
            return
        self.idled = False

        self.attempt += 1
        self.freeze = False
        # back off straight up before looking for a new grasp
        if self.p_cmd is not None:
            self.closure = 0.0 if self.closure < 0.6 else PRE_CLOSURES[0]
            if self.p_cmd[2] < 0.9:
                up = np.array([self.p_cmd[0], self.p_cmd[1], 0.93])
                yield from self.move_cart(up, self.th_cmd)
        _, th, roll, q_hi, pre, offset = self.choose_grasp()
        self.roll = roll
        self.closure = pre
        above = self.pos(self.target) + offset + [0, 0, APPROACH]

        # approach (joint space, between poses that are both well above the cubes)
        yield from self.move_joint(q_hi)
        self.p_cmd, self.th_cmd = above.copy(), th
        yield from self.wait(0.2)

        # descend
        g = self.pos(self.target) + offset
        yield from self.move_cart(np.array([g[0], g[1], g[2] + 0.04]), th, speed=0.25)
        g = self.pos(self.target) + offset
        yield from self.move_cart(g, th, speed=0.1)
        yield from self.wait(0.24)
        # fine correction of the site position from the measured pose
        err = g - np.array(self.obs["grasp_site_pos"])
        if np.linalg.norm(err) > 0.005:
            yield from self.move_cart(g + np.clip(err, -0.012, 0.012), th, speed=0.05, min_t=0.24)
            yield from self.wait(0.16)

        # close
        self.freeze = True
        while self.closure < 1.0:
            self.closure = min(1.0, self.closure + 1.6 * DT)
            yield
        yield from self.wait(0.32)

        # lift
        self.freeze = False
        carry_z = max(self.pos(self.dest)[2] + 0.115, 0.92)
        lift = np.array([self.p_cmd[0], self.p_cmd[1], carry_z])
        yield from self.move_cart(lift, th, speed=0.25)
        yield from self.wait(0.12)
        if not self.holding() or self.pos(self.target)[2] < self.table + 0.06:
            return

        # choose placement yaw
        dst = self.pos(self.dest)
        place_th = th
        best = None
        for dth in (0.0, -0.5, 0.5, -1.0, 1.0, -1.5, 1.5):
            t2 = wrap(th + dth)
            # solve at the lowest point of the placement: that is where the elbow nears the torso
            c, q = self.solve(np.array([dst[0], dst[1], dst[2] + 0.06]), t2, [self.q_des])
            if best is None or c < best[0] - 0.003:
                best, place_th = (c, q), t2
            if c < 0.003:
                break
        q_low = best[1]

        offset_h = self.held_offset()

        def site_for(cube_goal):
            return cube_goal - rot(place_th, self.roll) @ offset_h

        dst = self.pos(self.dest)
        over = site_for(dst + [0, 0, 0.11])
        over[2] = max(over[2], carry_z)
        # joint-space transport to a solution that is known not to press into the torso
        yield from self.move_joint(self.solve(over, place_th, [q_low])[1], speed=1.1)
        self.p_cmd, self.th_cmd = over.copy(), place_th
        yield from self.wait(0.24)
        if not self.holding():
            return

        # descend: re-measure the hand-to-cube offset while still clear of the destination
        offset_h = self.held_offset()
        dst = self.pos(self.dest)
        yield from self.move_cart(site_for(dst + [0, 0, 0.075]), place_th, speed=0.18)
        yield from self.wait(0.4)
        offset_h = self.held_offset()
        corr = np.zeros(2)
        height = 0.075
        for k in range(100):
            if not self.holding():
                return
            dst = self.pos(self.dest)
            cube = self.pos(self.target)
            gap = cube[2] - dst[2] - 0.05
            exy = dst[:2] - cube[:2]
            err = np.linalg.norm(exy)
            if gap > 0.006:
                corr = np.clip(corr + 0.1 * exy, -0.025, 0.025)
            if err < 0.006 or gap < 0.006 or (k > 40 and err < 0.012):
                height -= 0.0025
            height = max(height, 0.043)
            goal = site_for(np.array([dst[0], dst[1], dst[2] + height]))
            goal[:2] += corr
            self.p_cmd = goal
            self.q_des = self.ik(goal, place_th, self.q_des)[0]
            yield
            if gap < 0.0025 and height < 0.056:
                break
            if height <= 0.043 and k > 30:
                break
        self.freeze = True
        yield from self.wait(0.2)

        # release
        for c in (0.6, 0.45, 0.35, 0.25, 0.15, 0.05, 0.0):
            self.closure = c
            yield
        yield from self.wait(0.36)

        # retreat straight up
        self.freeze = False
        up = self.p_cmd + [0, 0, 0.09]
        yield from self.move_cart(up, place_th, speed=0.15)
        yield from self.wait(0.8)
