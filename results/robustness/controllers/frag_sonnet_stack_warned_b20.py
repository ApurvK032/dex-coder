import copy

import numpy as np
import mujoco

DOWN = np.array([0.0, 0.0, -1.0])


def wrap(a, period=2 * np.pi):
    return (a + period / 2) % period - period / 2


def topdown(theta):
    x = np.array([np.cos(theta), np.sin(theta), 0.0])
    z = np.cross(x, DOWN)
    return np.column_stack([x, DOWN, z])


PHI = 0.25  # fingers pitched slightly downward for the grasp
PRE = 0.15  # fingers slightly curled during the approach


def grasp_rot(theta, phi=PHI):
    c, s = np.cos(phi), np.sin(phi)
    return topdown(theta) @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-6:
        return v / 2
    return v * a / (2 * np.sin(a) + 1e-12)


class Controller:
    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site(robot.grasp_site).id
        self.qadr = np.array(robot.arm_qpos_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.home = np.array(robot.home_arm, float)
        self.dt = robot.control_dt
        self.table = robot.table_height
        self.h = robot.block_half_size

        self.b = np.zeros(7)          # sensor offset: reading = true + b
        self.locked = {}              # joint index -> reading value
        self.q_cmd = self.home.copy()  # in reading (command) space
        self.closure = 0.0
        self.limp_index = False
        self.limp_middle = False
        self.obs = None
        self.phase = "init"
        self.gen = None
        self.hand_pts = self._hand_points()
        self.q_first = None
        self.moved = np.zeros(7)
        self.stuck_count = np.zeros(7, int)
        self.failed = []

    # ------------------------------------------------------------------ kinematics
    def _hand_points(self):
        m = self.m
        out = []
        names = ["right_wrist_yaw_link"] + [
            "right_hand_%s_link" % n for n in
            ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")]
        for n in names:
            bid = m.body(n).id
            for g in range(m.ngeom):
                if m.geom_bodyid[g] == bid and m.geom_contype[g] and m.geom_type[g] == 7:
                    mid = m.geom_dataid[g]
                    va, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                    out.append((g, np.array(m.mesh_vert[va:va + nv], float)))
        return out

    def _set(self, q_true, hand=None):
        self.d.qpos[:] = self.obs["kin"].qpos
        self.d.qpos[self.qadr] = q_true
        if hand is not None:
            self.d.qpos[self.hadr] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q_true):
        self._set(q_true)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def lowest(self, q_true, hand):
        self._set(q_true, hand)
        z = 9.0
        for g, V in self.hand_pts:
            z = min(z, self.d.geom_xpos[g][2] + (V @ self.d.geom_xmat[g].reshape(3, 3)[2]).min())
        return z

    def ik(self, p, R, q0, iters=40, posture=True):
        """q in TRUE space."""
        lo, hi = self.lo - self.b, self.hi - self.b
        q = np.array(q0, float)
        free = np.ones(7, bool)
        for j, v in self.locked.items():
            free[j] = False
            q[j] = v - self.b[j]
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        W = 0.25  # orientation weight
        for it in range(iters):
            self._set(q)
            pc = self.d.site_xpos[self.site]
            Rc = self.d.site_xmat[self.site].reshape(3, 3)
            ep = p - pc
            er = rotvec(R @ Rc.T)
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3 and it > 2:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, self.dadr], W * jr[:, self.dadr]])[:, free]
            e = np.concatenate([ep, W * er])
            n = np.linalg.norm(e)
            if n > 0.15:
                e = e * 0.15 / n
            lam = 0.008
            JJ = J @ J.T + lam ** 2 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJ, e)
            if posture:
                N = np.eye(free.sum()) - J.T @ np.linalg.solve(JJ, J)
                dq = dq + N @ (0.05 * (self.home - q)[free])
            q[free] = np.clip(q[free] + dq, lo[free] + 0.01, hi[free] - 0.01)
        pc, Rc = self.fk(q)
        err = np.linalg.norm(p - pc) + 0.1 * np.linalg.norm(rotvec(R @ Rc.T))
        return q, err

    # ------------------------------------------------------------------ helpers
    def q_meas_true(self):
        return self.obs["qpos"][:7] - self.b

    def pose_cmd(self):
        return self.fk(self.q_cmd - self.b)

    def pose_meas(self):
        return self.fk(self.q_meas_true())

    def block(self, name):
        return np.array(self.obs["blocks"][name]["pos"], float)

    def action(self):
        return np.concatenate([self.q_cmd, [self.closure]])

    def send_q(self, q_reading, speed=2.0):
        step = np.clip(q_reading - self.q_cmd, -speed * self.dt, speed * self.dt)
        self.q_cmd = np.clip(self.q_cmd + step, self.lo, self.hi)

    # ------------------------------------------------------------------ primitives
    def wait(self, n):
        for _ in range(n):
            yield self.action()

    def watch_joints(self):
        """A joint is stuck if it was told to travel and never moved at all."""
        o = self.obs
        if self.q_first is None:
            self.q_first = np.array(o["qpos"][:7], float)
            self.t_first = np.array(o["arm_target"], float)
            return
        moved = np.abs(o["qpos"][:7] - self.q_first)
        self.moved = np.maximum(self.moved, moved)
        told = np.abs(o["arm_target"] - self.t_first)
        for j in range(7):
            if j in self.locked:
                if moved[j] > 0.1:
                    del self.locked[j]
            elif self.moved[j] < 0.02 and told[j] > 0.2:
                self.stuck_count[j] += 1
                if self.stuck_count[j] >= 8 and len(self.locked) < 2:
                    self.locked[j] = float(o["qpos"][j])
                    self.replan = True
                    print("joint", j, "is stuck at", round(self.locked[j], 3))

    def settle(self, timeout=1.6, tol=0.006):
        n = 0
        calm = 0
        while n < timeout / self.dt:
            o = self.obs
            err = o["qpos"][:7] - o["arm_target"]
            ok = (np.abs(o["arm_target"] - self.q_cmd).max() < 2e-3
                  and abs(o["closure"] - self.closure) < 1e-3
                  and np.abs(err).max() < tol
                  and np.abs(o["qvel"][:7]).max() < 0.06)
            calm = calm + 1 if ok else 0
            if calm >= 2:
                return
            n += 1
            yield self.action()

    def move_line(self, p, R, speed=0.35, rspeed=2.0, settle=True, timeout=1.6):
        """Cartesian straight line from the commanded pose to (p, R)."""
        p0, R0 = self.pose_cmd()
        rv = rotvec(R @ R0.T)
        dist = np.linalg.norm(p - p0)
        ang = np.linalg.norm(rv)
        n = max(1, int(np.ceil(max(dist / (speed * self.dt), ang / (rspeed * self.dt)))))
        q = self.q_cmd - self.b
        for i in range(1, n + 1):
            s = i / n
            s = 0.5 * s + 0.5 * (s * s * (3 - 2 * s))
            pi = p0 + s * (p - p0)
            a = s * ang
            if ang > 1e-6:
                k = rv / ang
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                Ri = (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K) @ R0
            else:
                Ri = R
            q, _ = self.ik(pi, Ri, q, iters=12)
            self.send_q(q + self.b)
            yield self.action()
        q, err = self.ik(p, R, q, iters=40)
        goal = np.clip(q + self.b, self.lo, self.hi)
        while np.abs(goal - self.q_cmd).max() > 1e-6:
            self.send_q(goal)
            yield self.action()
        if settle:
            yield from self.settle(timeout=timeout)

    def move_joint(self, q_true, speed=1.6):
        goal = np.clip(q_true + self.b, self.lo, self.hi)
        start = self.q_cmd.copy()
        n = max(1, int(np.ceil(np.abs(goal - start).max() / (speed * self.dt))))
        for i in range(1, n + 1):
            self.send_q(start + (goal - start) * i / n)
            yield self.action()
        yield from self.settle()

    # ------------------------------------------------------------------ planning
    def best_theta(self, yaw, pts, target):
        """Pick a hand heading aligned with a cube face that is reachable at all pts."""
        best = None
        pref = float(np.clip(0.15 + 3.0 * (pts[0][1] + 0.23), -0.25, 0.55))
        for k in range(4):
            th = wrap(yaw + k * np.pi / 2)
            if abs(wrap(th - pref)) > 1.7:
                continue
            q = self.home - self.b
            base = 0.25 * abs(wrap(th - pref))
            # prefer another pair of faces after a failed grasp
            base += 0.3 * sum(abs(wrap(th - f)) < 0.5 for f in self.failed)
            qs = []
            for p in pts:
                q, err = self.ik(p, grasp_rot(th), q, iters=60)
                base += 40 * err
                margin = np.minimum(q - (self.lo - self.b), (self.hi - self.b) - q).min()
                base += max(0, 0.15 - margin)
                qs.append(q)
            # flatten the hand or keep the fingers straight if they would hit something
            for phi, pre, extra in ((PHI, PRE, 0.0), (PHI, 0.0, 0.1), (0.1, PRE, 0.2), (0.1, 0.0, 0.25)):
                qg, err = self.ik(pts[0], grasp_rot(th, phi), qs[0], iters=30)
                cost = base + extra + 40 * err + self.clutter(qg, pre, target)
                if best is None or cost < best[0]:
                    best = (cost, th, phi, pre)
        return best[1], best[2], best[3]

    def clutter(self, q_true, closure, target):
        """How far the hand at this pose would reach into a bin or another cube."""
        c = min(closure, 0.5) * 2
        hand = np.array([0, 0.25, 0, 1.5 * c, 0.4 * c, 1.5 * c, 0.4 * c])
        self._set(q_true, hand)
        pts = np.vstack([self.d.geom_xpos[g] + V @ self.d.geom_xmat[g].reshape(3, 3).T
                         for g, V in self.hand_pts])
        cost = 0.0
        outer = self.robot.bin_inner_half_size + self.robot.bin_wall_thickness
        for bn in self.robot.bin_xy.values():
            inside = np.all(np.abs(pts[:, :2] - np.array(bn)) < outer + 0.006, axis=1)
            if inside.any():
                pen = self.table + self.robot.bin_wall_height + 0.008 - pts[inside, 2].min()
                if pen > 0:
                    cost += 0.3 + 30 * pen
        for name in self.obs["blocks"]:
            if name == target:
                continue
            b = self.block(name)
            inside = np.linalg.norm(pts[:, :2] - b[:2], axis=1) < 0.035
            if inside.any():
                pen = b[2] + self.h + 0.006 - pts[inside, 2].min()
                if pen > 0:
                    cost += 0.3 + 30 * pen
        return cost

    def probe_spot(self):
        obstacles = [self.block(n)[:2] for n in self.obs["blocks"]]
        bins = [np.array(v, float) for v in self.robot.bin_xy.values()]
        tgt = self.block(self.task["target"])[:2]
        cand = []
        for x in np.arange(0.22, 0.325, 0.02):
            for y in np.arange(-0.30, -0.05, 0.02):
                # thumb tip touches ~4.5 cm behind the site
                c = np.array([x, y])
                t = c - 0.045 * np.array([np.cos(0.15), np.sin(0.15)])
                dmin = min(min(np.linalg.norm(c - o), np.linalg.norm(t - o)) for o in obstacles)
                # the thumb must stay outside the bins
                if any(np.all(np.abs(t - bn) < 0.10) for bn in bins):
                    continue
                score = min(dmin, 0.11) * 10 - np.linalg.norm(c - tgt) - 0.3 * np.linalg.norm(c - np.array([0.22, -0.22]))
                cand.append((score, c))
        cand.sort(key=lambda s: -s[0])
        R = topdown(0.15)
        for _, c in cand[:8]:
            q = self.home - self.b
            ok = True
            for z in (0.14, 0.03, -0.035):
                q, err = self.ik(np.array([c[0], c[1], self.table + z]), R, q, iters=60)
                ok = ok and err < 2e-3
            if ok:
                return c
        return cand[0][1]

    # ------------------------------------------------------------------ calibration
    def free_space_predictor(self):
        sm = copy.deepcopy(self.m)
        # keep the robot's self-collisions, remove everything it could bump into
        for g in range(sm.ngeom):
            name = sm.body(sm.geom_bodyid[g]).name
            if not ("right_" in name or "left_" in name or "torso" in name
                    or "pelvis" in name or "waist" in name or "head" in name):
                sm.geom_contype[g] = 0
                sm.geom_conaffinity[g] = 0
        sd = mujoco.MjData(sm)
        aid = [sm.actuator(n).id for n in self.robot.arm_joints]
        hid = [sm.actuator(n).id for n in self.robot.hand_joints]
        sd.qpos[:] = self.obs["kin"].qpos
        sd.qvel[self.dadr] = self.obs["qvel"][:7]
        nsub = int(round(self.dt / sm.opt.timestep))

        def step(o):
            sd.ctrl[aid] = o["arm_target"]
            sd.ctrl[hid] = o["qpos"][7:]
            sd.qpos[self.hadr] = o["qpos"][7:]
            for _ in range(nsub):
                mujoco.mj_step(sm, sd)
            return sd.qpos[self.qadr].copy()
        return step

    # ------------------------------------------------------------------ calibration (main)
    def calibrate(self):
        """Test the fingers, then touch the table to find a shoulder sensor offset."""
        spot = self.probe_spot()
        R = topdown(0.15)
        start = np.array([spot[0], spot[1], self.table + 0.14])
        # finger test while travelling
        self.closure = 1.0
        travel = self.move_line(start, R, speed=0.4)
        k = 0
        closed_count = 0
        while True:
            a = next(travel, None)
            o = self.obs
            if o["closure"] > 0.99:
                closed_count += 1
            if closed_count >= 9:
                break
            k += 1
            if k > 60:
                break
            yield self.action() if a is None else np.r_[a[:7], self.closure]
        hq = np.array(self.obs["qpos"][7:])
        self.limp_index = hq[3] < 0.6 and hq[4] < 0.2
        self.limp_middle = hq[5] < 0.6 and hq[6] < 0.2
        print("hand closed q", np.round(hq, 2), "limp_index", self.limp_index, "limp_middle", self.limp_middle)
        self.closure = 0.0
        yield from travel
        if self.locked:
            yield from self.move_line(start, R)

        # descend until something is felt
        p0, _ = self.pose_cmd()
        depth = 0.205
        speed = 0.07
        n = int(depth / (speed * self.dt))
        q = self.q_cmd - self.b
        path = []
        for i in range(1, n + 1):
            q, _ = self.ik(p0 + np.array([0, 0, -depth * i / n]), R, q, iters=8)
            path.append(np.clip(q + self.b, self.lo, self.hi))
        # predict free-space motion with a copy of the model: what differs is contact
        predict = self.free_space_predictor()
        base = []
        contact = None
        i = 0
        idle = 0
        while contact is None and idle < 20:
            if i < len(path):
                self.send_q(path[i])
                i += 1
            yield self.action()
            o = self.obs
            res = o["qpos"][:7] - predict(o)
            if i >= len(path) and np.abs(o["arm_target"] - self.q_cmd).max() < 1e-4:
                idle += 1
            ref = np.median(np.array(base[-10:]), axis=0) if base else res
            dev = np.abs(res - ref)
            dev[list(self.locked)] = 0
            near = self.lowest(o["qpos"][:7] - self.b, o["qpos"][7:]) - self.table < 0.055
            if len(base) >= 4 and dev.max() > 0.006 and near:
                contact = (o["qpos"][:7].copy(), o["qpos"][7:].copy())
            else:
                base.append(res.copy())
        if contact is not None:
            qm, hm = contact
            e0 = np.array([1.0, 0, 0, 0, 0, 0, 0])
            grid = np.linspace(-0.22, 0.22, 89)
            res = [abs(self.lowest(qm - g * e0, hm) - self.table) for g in grid]
            b = float(grid[int(np.argmin(res))])
            if min(res) > 0.008 or abs(b) > 0.2:
                b = 0.0
            eight = np.deg2rad(8.0)
            if abs(b) < np.deg2rad(3.6):
                snap = 0.0
            elif abs(abs(b) - eight) < np.deg2rad(3.6):
                snap = np.sign(b) * eight
            else:
                snap = b
            print("contact: raw shoulder offset %.1f deg -> %.1f deg" % (np.rad2deg(b), np.rad2deg(snap)))
            self.b[0] = snap
        else:
            print("no contact felt")
        # lift straight up
        p, _ = self.pose_cmd()
        yield from self.move_line(np.array([p[0], p[1], self.table + 0.13]), R, speed=0.35, settle=False)

    # ------------------------------------------------------------------ pick and place
    def grasp_offset(self, R):
        """Where the site should be relative to the cube centre."""
        xh = np.cross(R[:, 2], np.array([0.0, 0.0, 1.0]))  # horizontal finger direction
        if np.dot(xh, R[:, 0]) < 0:
            xh = -xh
        off = -0.008 * xh + np.array([0.0, 0.0, 0.0045])
        if self.limp_index and not self.limp_middle:
            off += 0.012 * R[:, 2]   # cube moves toward the middle finger
        elif self.limp_middle and not self.limp_index:
            off -= 0.012 * R[:, 2]
        return off

    def pick(self, name, attempt):
        c = self.block(name)
        yaw = self.obs["blocks"][name]["yaw"]
        dest = self.block(self.task["destination"])
        above_z = max(c[2] + 0.11, self.table + 0.135)
        th, phi, pre = self.best_theta(yaw, [np.array([c[0], c[1], c[2] + 0.006]),
                                             np.array([c[0], c[1], above_z]),
                                             np.array([dest[0], dest[1], dest[2] + 0.06])], name)
        R = grasp_rot(th, phi)
        off = self.grasp_offset(R)
        # retry pattern to cover unknown calibration errors: (along fingers, sideways, up)
        jx, jz, jy = [(0, 0, 0), (-0.008, 0, 0.004), (0.008, 0, -0.004), (0, 0.012, 0),
                      (0, -0.012, 0), (0.018, 0, 0), (-0.018, 0, 0), (0, 0, -0.02)][attempt % 8]
        xh = topdown(th)[:, 0]
        off = off + jx * xh + jz * R[:, 2] + np.array([0, 0, jy])

        p_now, _ = self.pose_cmd()
        if p_now[2] < self.table + 0.125:
            yield from self.move_line(np.array([p_now[0], p_now[1], self.table + 0.14]), R, speed=0.3, settle=False)
        c = self.block(name)
        self.closure = pre
        yield from self.move_line(np.array([c[0], c[1], above_z]) + off * [1, 1, 0], R, speed=0.4)
        c = self.block(name)
        goal = c + off
        yield from self.move_line(goal, R, speed=0.17, timeout=0.8)
        # close
        for k in range(1, 21):
            self.closure = pre + (1 - pre) * k / 20
            yield self.action()
        yield from self.settle(timeout=0.6)
        yield from self.wait(4)
        p_now, _ = self.pose_cmd()
        yield from self.move_line(np.array([p_now[0], p_now[1], above_z + 0.01]), R, speed=0.3, timeout=0.8)
        c = self.block(name)
        pm, _ = self.pose_meas()
        held = c[2] > self.table + 0.07 and np.linalg.norm(c - pm) < 0.08
        print("t=%.2f pick %s attempt %d held=%s cube-site=%s th=%.2f" % (
            self.obs["t"], name, attempt, held, np.round(c - pm, 3), th))
        return held, R

    def open_hand(self):
        c0 = self.closure
        for k in range(1, 9):
            self.closure = max(0.0, c0 * (1 - k / 8))
            yield self.action()
        n = 0
        while n < 30 and self.obs["closure"] > 1e-3:
            n += 1
            yield self.action()
        yield from self.wait(7)

    def place(self, name, R):
        dname = self.task["destination"]
        for stage, (dz, speed) in enumerate([(0.065, 0.4), (0.014, 0.15), (-0.002, 0.05)]):
            dest = self.block(dname)
            c = self.block(name)
            if c[2] < self.table + 0.05 and stage < 2:
                return False
            want = dest + np.array([0, 0, 2 * self.h + dz])
            p_cmd, _ = self.pose_cmd()
            goal = p_cmd + (want - c)
            if stage == 0:
                # arc: keep height while travelling
                top = max(goal[2], p_cmd[2])
                yield from self.move_line(np.array([goal[0], goal[1], top]), R, speed=speed, settle=False)
                yield from self.move_line(goal, R, speed=0.25)
            else:
                yield from self.move_line(goal, R, speed=speed, timeout=0.7)
        # extra corrections if not yet seated / centred
        for it in range(5):
            dest = self.block(dname)
            c = self.block(name)
            want = dest + np.array([0, 0, 2 * self.h - 0.0015])
            e = want - c
            if np.linalg.norm(e[:2]) < 0.007 and c[2] - dest[2] < 2 * self.h + 0.002:
                break
            if it >= 3 and np.linalg.norm(e[:2]) < 0.015 and c[2] - dest[2] < 2 * self.h + 0.006:
                break
            if c[2] < self.table + 0.05:
                return False
            p_cmd, _ = self.pose_cmd()
            if np.linalg.norm(e[:2]) > 0.007 and c[2] - dest[2] < 2 * self.h + 0.003:
                yield from self.move_line(p_cmd + np.array([0, 0, 0.012]), R, speed=0.08, settle=False)
                p_cmd, _ = self.pose_cmd()
                e = e + np.array([0, 0, 0.012])
                yield from self.move_line(p_cmd + e * [1, 1, 0], R, speed=0.08, timeout=0.6)
                p_cmd, _ = self.pose_cmd()
                e = self.block(dname) + np.array([0, 0, 2 * self.h - 0.0015]) - self.block(name)
            yield from self.move_line(p_cmd + e, R, speed=0.05, timeout=0.6)
        print("t=%.2f release rel=%s" % (self.obs["t"], np.round(self.block(name) - self.block(dname), 4)))
        yield from self.open_hand()
        p_cmd, _ = self.pose_cmd()
        yield from self.move_line(p_cmd + np.array([0, 0, 0.075]), R, speed=0.2, timeout=0.8)
        return True

    def stacked(self):
        a = self.block(self.task["target"])
        d = self.block(self.task["destination"])
        return np.linalg.norm(a[:2] - d[:2]) < 0.02 and abs(a[2] - d[2] - 2 * self.h) < 0.01

    def plan(self):
        yield from self.calibrate()
        name = self.task["target"]
        attempt = 0
        while True:
            if self.stacked() and self.obs["closure"] < 0.05:
                # hands off and still: just hold while the result is judged
                yield from self.wait(5)
                continue
            held, R = yield from self.pick(name, attempt)
            if not held:
                attempt += 1
                self.failed.append(float(np.arctan2(R[1, 0], R[0, 0])))
                yield from self.open_hand()
                p_cmd, _ = self.pose_cmd()
                yield from self.move_line(np.array([p_cmd[0], p_cmd[1], self.table + 0.15]), R, speed=0.3,
                                          settle=False)
                # if grasps keep missing, the shoulder sensor estimate may be wrong
                if attempt in (3, 4, 5):
                    if attempt == 3:
                        b_est = float(self.b[0])
                        others = [v for v in np.deg2rad([0.0, 8.0, -8.0]) if abs(v - b_est) > np.deg2rad(4)]
                    self.b[0] = (others[0], others[1], b_est)[attempt - 3]
                    print("trying shoulder offset %.1f deg" % np.rad2deg(self.b[0]))
                continue
            yield from self.place(name, R)

    def act(self, obs):
        self.obs = obs
        if self.gen is None:
            self.q_cmd = np.array(obs["arm_target"], float)
            self.gen = self.plan()
        self.watch_joints()
        return next(self.gen)
