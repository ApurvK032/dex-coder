"""Cube stacking controller for the G1 right arm.

Robust to: joint sensor offset (estimated by touching the table with the thumb),
command latency (every phase waits until the robot has actually done it), limp
fingers (detected during the first motion), stuck joints, and failed grasps
(retry). Placement is closed loop on the true cube poses.
"""
import mujoco
import numpy as np

UP = np.array([0.0, 0.0, 1.0])
DEBUG = False
# grasp used when the thumb gives no force (found by search in simulation)
THUMB_C = (0.015, -0.034, -0.006)
THUMB_PITCH = -0.29
THUMB_ROLL = 0.5


def log(*a):
    if DEBUG:
        print(*a)


def quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def rot_vec(R):
    """Rotation vector of a rotation matrix."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def rot_exp(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(v, float) / a, a)
    return quat_mat(q)


def topdown(psi):
    """Palm down (site y = -z world), fingers toward yaw psi."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = -UP
    return np.column_stack([x, y, np.cross(x, y)])


def tilt_fix(Rc):
    """World rotation that brings the cube's most vertical face axis to vertical."""
    k = int(np.argmax(np.abs(Rc[2])))
    a = Rc[:, k] * np.sign(Rc[2, k])
    axis = np.cross(a, UP)
    s = np.linalg.norm(axis)
    if s < 1e-6:
        return np.zeros(3)
    return axis / s * np.arctan2(s, a[2])


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(robot.model)
        self.site = robot.model.site(robot.grasp_site).id
        self.lo = np.asarray(robot.arm_lower, float)
        self.hi = np.asarray(robot.arm_upper, float)
        self.home = np.asarray(robot.home_arm, float)
        self.H = robot.block_half_size
        self.table = robot.table_height
        self.target = task["target"]
        self.dest = task["destination"]
        self.offset = np.zeros(7)        # sensor reading - true angle
        self.free = np.ones(7, bool)     # joints that move
        self.stuck_val = np.zeros(7)
        self.limp = {"thumb": False, "index": False, "middle": False}
        self.cmd = self.home.copy()
        self.closure = 0.0
        self.obs = None
        self.hand_test = 0
        self.hand_tested = False
        self.thumb_geoms = self._geoms("right_hand_thumb_2_link")
        self.qmin = None
        self.qmax = None
        self.gen = self._script()

    # ------------------------------------------------------------- kinematics
    def _geoms(self, body):
        b = self.m.body(body).id
        out = []
        for g in range(self.m.ngeom):
            if self.m.geom_bodyid[g] == b and self.m.geom_contype[g] and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.m.geom_dataid[g]
                adr, n = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
                out.append((g, np.array(self.m.mesh_vert[adr:adr + n], float)))
        return out

    def _set(self, q_true, hand=None):
        self.d.qpos[self.r.arm_qpos_adr] = q_true
        if hand is not None:
            self.d.qpos[self.r.hand_qpos_adr] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q_sensor, offset=None):
        off = self.offset if offset is None else offset
        self._set(q_sensor - off)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def pose(self):
        """Grasp site pose now (corrected for the estimated sensor offset)."""
        return self.fk(self.obs["qpos"][:7])

    def thumb_tip(self, q_sensor, hand, offset=None):
        off = self.offset if offset is None else offset
        self._set(q_sensor - off, hand)
        best = None
        for g, v in self.thumb_geoms:
            w = v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
            low = w[w[:, 2] < w[:, 2].min() + 0.0015].mean(0)
            low[2] = w[:, 2].min()
            if best is None or low[2] < best[2]:
                best = low
        return best

    def collisions(self, q_sensor, ignore=()):
        """Number of arm/hand contacts with torso, table, bins, cubes or other parts."""
        m, d = self.m, self.d
        self._set(q_sensor - self.offset, np.array([0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0]))
        for name in ("red", "green", "blue"):
            adr = m.jnt_qposadr[m.joint("block_%s_joint" % name).id]
            d.qpos[adr:adr + 3] = self.obs["blocks"][name]["pos"]
            d.qpos[adr + 3:adr + 7] = self.obs["blocks"][name]["quat"]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_collision(m, d)
        n = 0
        arm = ("right_shoulder", "right_elbow", "right_wrist", "right_hand")
        for i in range(d.ncon):
            con = d.contact[i]
            a = m.body(m.geom_bodyid[con.geom1]).name
            b = m.body(m.geom_bodyid[con.geom2]).name
            if not (a.startswith(arm) or b.startswith(arm)):
                continue
            if "right_hand_thumb_2_link" in (a, b) and "table" in (a, b):
                continue
            if a in ignore or b in ignore:
                continue
            n += 1
        return n

    def ik(self, p, R, q0, iters=60):
        """q0 and the result are in sensor coordinates. Returns q, pos err, rot err."""
        off = self.offset
        lo = np.maximum(self.lo, self.lo - off)
        hi = np.minimum(self.hi, self.hi - off)
        q = np.clip(q0 - off, lo, hi)
        q[~self.free] = self.stuck_val[~self.free] - off[~self.free]
        rest = self.home - off
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        dofs = self.r.arm_dof_adr
        for it in range(iters + 1):
            self._set(q)
            ep = p - self.d.site_xpos[self.site]
            eo = rot_vec(R @ self.d.site_xmat[self.site].reshape(3, 3).T)
            if it == iters or (np.linalg.norm(ep) < 5e-4 and np.linalg.norm(eo) < 5e-3):
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, dofs], 0.3 * jr[:, dofs]]) * self.free
            e = np.r_[ep, 0.3 * eo]
            Ji = J.T @ np.linalg.inv(J @ J.T + 2e-5 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.03 * (rest - q) * self.free)
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq * self.free, lo, hi)
        return q + off, np.linalg.norm(ep), np.linalg.norm(eo)

    def solve(self, p, R):
        """IK with a few restarts, for goal poses."""
        best = None
        rng = np.random.default_rng(1)
        for k in range(4):
            q0 = self.home if k == 0 else self.cmd if k == 1 else self.home + rng.normal(0, 0.4, 7)
            q, ep, eo = self.ik(p, R, q0, 120)
            cost = ep + 0.1 * eo + (0.05 if self.collisions(q) else 0.0)
            if best is None or cost < best[0]:
                best = (cost, q, ep, eo)
            if cost < 0.003:
                break
        return best

    # ---------------------------------------------------------------- motion
    def action(self):
        return np.r_[self.cmd, self.closure]

    def settled(self):
        o = self.obs
        return (np.abs(o["arm_target"] - np.clip(self.cmd, self.lo, self.hi)).max() < 2e-3
                and abs(o["closure"] - self.closure) < 2e-3
                and np.abs(o["qvel"][:7]).max() < 0.06
                and np.abs(o["qvel"][7:]).max() < 0.3)

    def wait(self, max_s=1.4, min_steps=2):
        n = 0
        while True:
            yield self.action()
            n += 1
            if n >= min_steps and self.settled():
                break
            if n >= max_s / 0.04:
                break
        self.check_stuck()

    def check_stuck(self):
        o = self.obs
        if np.abs(o["qvel"][:7]).max() > 0.04:
            return
        err = np.abs(o["qpos"][:7] - o["arm_target"])
        moved = self.qmax - self.qmin
        for j in range(7):
            # stuck: commanded well away but the reading never changed at all
            if err[j] > 0.12 and moved[j] < 0.02 and self.free[j] and self.free.sum() > 5:
                log("joint stuck", j, err[j])
                self.free[j] = False
                self.stuck_val[j] = o["qpos"][j]

    def move_joints(self, q, closure=None, speed=0.07, wait=True):
        if closure is not None:
            self.closure = closure
        start = self.cmd.copy()
        n = max(1, int(np.ceil(np.abs(q - start).max() / speed)))
        for k in range(1, n + 1):
            self.cmd = start + (q - start) * k / n
            yield self.action()
        if wait:
            yield from self.wait()

    def move_line(self, p, R, speed=0.25, wait=True, rot_speed=1.5):
        """Straight line in Cartesian space from the commanded pose."""
        p0, R0 = self.fk(self.cmd)
        rv = rot_vec(R @ R0.T)
        dist = np.linalg.norm(p - p0)
        n = max(1, int(np.ceil(max(dist / speed, np.linalg.norm(rv) / rot_speed) / 0.04)))
        for k in range(1, n + 1):
            s = k / n
            q, _, _ = self.ik(p0 + (p - p0) * s, rot_exp(rv * s) @ R0, self.cmd, 12)
            self.cmd = self.cmd + np.clip(q - self.cmd, -0.08, 0.08)
            yield self.action()
        q, ep, eo = self.ik(p, R, self.cmd, 40)
        yield from self.move_joints(q, wait=wait)

    def ramp_closure(self, c, secs):
        c0 = self.closure
        n = max(1, int(secs / 0.04))
        for k in range(1, n + 1):
            self.closure = c0 + (c - c0) * k / n
            yield self.action()

    # ----------------------------------------------------------- finger test
    def watch_hand(self):
        o = self.obs
        if self.hand_tested:
            return
        if o["closure"] >= 0.74:
            self.hand_test += 1
        if self.hand_test >= 8:
            h = o["qpos"][7:]
            self.limp["thumb"] = bool(abs(h[1] - (-0.12)) > 0.2 and abs(h[2] - (-0.2)) > 0.12)
            self.limp["index"] = bool(h[3] < 0.7)
            self.limp["middle"] = bool(h[5] < 0.7)
            self.hand_tested = True
            log("hand test", h.round(2), self.limp)

    # ----------------------------------------------------------------- phases
    def block(self, color):
        return np.array(self.obs["blocks"][color]["pos"], float)

    def on_table(self, p):
        return 0.1 < p[0] < 0.55 and -0.45 < p[1] < 0.25 and p[2] > self.table

    def probe_spot(self):
        """A free table spot near the target whose probe pose is reachable."""
        t = self.block(self.target)
        others = [self.block(c) for c in ("red", "green", "blue")]
        cands = []
        for rad in (0.085, 0.1, 0.12, 0.14):
            for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                p = t[:2] + rad * np.array([np.cos(a), np.sin(a)])
                if not (0.18 <= p[0] <= 0.3 and -0.33 <= p[1] <= -0.1):
                    continue
                clear = min(np.linalg.norm(p - o[:2]) for o in others)
                if any(np.linalg.norm(p - np.array(b)) < 0.13 for b in self.r.bin_xy.values()):
                    continue
                cands.append((min(clear, 0.11) - 0.2 * rad, p))
        cands.sort(key=lambda c: -c[0])
        for _, p in cands[:10]:
            for psi in (20, -10, 45):
                R = topdown(np.radians(psi))
                _, q, ep, eo = self.solve(np.r_[p, self.table + 0.04], R)
                if ep < 0.004 and eo < 0.05 and not self.collisions(q):
                    return p, R
        return (cands[0][1] if cands else np.array([0.22, -0.2])), topdown(np.radians(20))

    def probe(self):
        """Lower the thumb until it touches the table; estimate the shoulder offset."""
        spot, R = self.probe_spot()
        # thumb tip relative to the grasp site in this orientation
        q, _, _ = self.ik(np.r_[spot, 0.9], R, self.home, 150)
        hand_open = np.array([0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0])
        ps, _ = self.fk(q)
        rel = self.thumb_tip(q, hand_open) - ps
        p_hi = np.r_[spot - rel[:2], self.table + 0.075 - rel[2]]
        p_lo = np.r_[spot - rel[:2], self.table - 0.075 - rel[2]]
        _, q_hi, ep, eo = self.solve(p_hi, R)
        log("probe at", spot.round(3), "ik err", ep, eo)
        # first leg with the fingers closed: tests which fingers respond
        start = self.cmd.copy()
        self.closure = 0.75
        yield from self.move_line(np.r_[p_hi[:2], max(p_hi[2] + 0.04, self.table + 0.17)], R,
                                  speed=0.45, wait=False, rot_speed=2.5)
        if self.hand_tested:
            self.closure = 0.0
        while not self.hand_tested:
            yield self.action()
            if self.obs["t"] > 4:
                break
        self.closure = 0.0
        yield from self.move_line(p_hi, R, speed=0.3)
        while np.abs(self.obs["qpos"][7:][[3, 5]]).max() > 0.2 and self.obs["t"] < 5:
            yield self.action()

        # descend slowly, watching for contact
        step = 0.0016
        hist = [self.obs["qpos"][7:10].copy()]
        errs = []
        z = p_hi[2]
        hits = 0
        contact = None
        moving = 0
        recent = []
        while z > p_lo[2]:
            recent.append(self.obs["qpos"][:7].copy())
            z -= step
            q, _, _ = self.ik(np.r_[p_hi[:2], z], R, self.cmd, 8)
            self.cmd = self.cmd + np.clip(q - self.cmd, -0.08, 0.08)
            yield self.action()
            o = self.obs
            # skip until the delayed motion has actually started and reached steady lag
            if np.abs(o["arm_target"] - start).max() > 0 and o["arm_target"] is not None:
                pt, _ = self.fk(o["arm_target"])
                if pt[2] < p_hi[2] - 0.004:
                    moving += 1
            hist.append(o["qpos"][7:10].copy())
            err = o["qpos"][:7] - o["arm_target"]
            errs.append(err)
            if moving < 5 or len(hist) < 9:
                continue
            # thumb deflection: recent mean against an earlier baseline (noise tolerant)
            old = np.array(hist[-14:-3])
            sigma = np.diff(np.array(hist[-14:-3]), axis=0).std() / np.sqrt(2)
            dh = np.abs(np.mean(hist[-3:], axis=0) - old.mean(0)).max()
            da = 0.0
            if len(errs) > 8:
                da = np.abs(np.mean(errs[-3:], axis=0) - np.mean(errs[-9:-3], axis=0)).max()
            thr = max(0.006, 4.0 * sigma)
            if da > 0.03 and dh <= thr:
                log("arm blocked during probe", da)
                break
            if dh > thr:
                hits += 1
            else:
                hits = 0
            if hits >= 2:
                qm = np.mean(recent[-2:], axis=0)
                contact = (qm, o["qpos"][7:].copy(), dh, da)
                break
        if contact is None:
            log("no table contact")
        else:
            qm, hm, dh, da = contact
            off = np.zeros(7)
            for _ in range(6):
                z0 = self.thumb_tip(qm, hm, off)[2]
                e = off.copy()
                e[0] += 0.01
                dz = (self.thumb_tip(qm, hm, e)[2] - z0) / 0.01
                if abs(dz) < 0.05:
                    break
                off[0] += np.clip((self.table - z0) / dz, -0.2, 0.2)
            z_rep = self.thumb_tip(qm, hm, np.zeros(7))[2] - self.table
            log("contact: reported tip height %.4f dh %.4f da %.4f offset %.2f deg t %.2f"
                % (z_rep, dh, da, np.degrees(off[0]), self.obs["t"]))
            if abs(z_rep) > 0.012 and abs(off[0]) < 0.3:
                self.offset = off
        # back off: go to a believed pose above the contact point
        self.cmd = self.obs["arm_target"].copy()
        p, _ = self.fk(self.cmd)
        yield from self.move_line(np.r_[p[:2], self.table + 0.16], R, speed=0.3, wait=False)

    def grasp_offset(self):
        """Where the cube center should be in the grasp site frame."""
        if self.limp["thumb"]:
            return np.array(THUMB_C)
        if self.limp["index"]:
            return np.array([0.008, -0.004, -0.02])
        if self.limp["middle"]:
            return np.array([0.0, -0.004, 0.015])
        return np.array([0.002, -0.003, 0.0])

    def reach_penalty(self, pos, R):
        """Keep the closing fingers and the thumb away from bins and other cubes."""
        others = [self.block(n) for n in ("red", "green", "blue") if n != self.target]
        cost = 0.0
        hb = self.r.bin_inner_half_size + self.r.bin_wall_thickness + 0.012
        for s, z, w in [(0.06, 0.028, 0.5), (0.085, 0.028, 0.8), (0.085, -0.028, 0.8),
                        (0.105, 0.0, 0.2), (-0.055, 0.0, 0.8)]:
            pt = pos + s * R[:, 0] + z * R[:, 2]
            for b in self.r.bin_xy.values():
                if np.abs(pt[:2] - np.array(b)).max() < hb:
                    cost += 1.6 * w
            for o in others:
                if np.linalg.norm(pt[:2] - o[:2]) < 0.04:
                    cost += w
        return cost

    def choose_grasp(self, c):
        pos = self.block(self.target)
        yaw = self.obs["blocks"][self.target]["yaw"]
        cands = []
        for k in range(-2, 3):
            limp = self.limp["thumb"]
            for dev in ((0.0, -0.1, 0.1) if limp else (0.0, -0.25, 0.25, -0.5, 0.5)):
                psi = yaw + k * np.pi / 2 + dev
                psi = (psi + np.pi) % (2 * np.pi) - np.pi
                if not np.radians(-80) <= psi <= np.radians(90):
                    continue
                R = topdown(psi)
                if limp:
                    # without a thumb: a tilted, rolled hand that wraps the fingers round the cube
                    R = R @ rot_exp(np.array([0, 0, THUMB_PITCH])) @ rot_exp(np.array([THUMB_ROLL, 0, 0]))
                pre = self.reach_penalty(pos, R) + 0.15 * abs(psi - np.radians(15)) + 0.8 * abs(dev)
                cands.append((pre, psi, R))
        cands.sort(key=lambda x: x[0])
        best = None
        for pre, psi, R in cands:
            if best is not None and pre - 0.15 > best[0]:
                break
            p = pos - R @ c
            _, q, ep, eo = self.solve(p, R)
            _, q2, ep2, eo2 = self.solve(p + 0.09 * UP, R)
            margin = min(np.min(np.minimum(q - self.lo, self.hi - q)), 0.25)
            cost = pre + 30 * (ep + ep2) + 3 * (eo + eo2) - 0.5 * margin
            touch = ("block_" + self.target, "table") if limp else ("block_" + self.target,)
            cost += 1.0 * bool(self.collisions(q, ignore=touch)) + 1.0 * bool(self.collisions(q2))
            if best is None or cost < best[0]:
                best = (cost, psi, R, p, ep, eo)
        log("grasp psi %.0f ik err %.3f %.3f cost %.2f" % (np.degrees(best[1]), best[4], best[5], best[0]))
        return best[2], best[3]

    def held(self):
        p, _ = self.pose()
        b = self.block(self.target)
        return b[2] > self.table + 0.05 and np.linalg.norm(b - p) < 0.09

    def pick(self, attempt):
        perturb = [(0, 0, 0), (0.0, -0.012, 0), (0.012, 0, 0), (-0.015, 0.0, 0),
                   (0.0, 0.014, 0), (0.0, -0.025, 0), (0.0, 0, 0.012), (0.0, 0, -0.012),
                   (0.025, -0.01, 0), (-0.025, -0.01, 0)]
        scale = 0.4 if self.limp["thumb"] else 1.0
        c = self.grasp_offset() + scale * np.array(perturb[attempt % len(perturb)])
        R, p = self.choose_grasp(c)
        yield from self.lift_to(self.table + 0.12)
        # travel high above the cube, then straight down
        pos = self.block(self.target)
        self.closure = 0.15
        yield from self.goto(p + 0.09 * UP, R)
        # correct any drift if the cube moved
        p = p + (self.block(self.target) - pos)
        yield from self.move_line(p, R, speed=0.2)
        yield from self.ramp_closure(1.0, 0.5)
        yield from self.wait(max_s=1.2, min_steps=5)
        p_now, _ = self.fk(self.cmd)
        yield from self.move_line(p_now + 0.1 * UP, R, speed=0.25)

    def lift_to(self, z):
        p, R = self.fk(self.cmd)
        if p[2] < z - 0.01:
            yield from self.move_line(np.r_[p[:2], z], R, speed=0.3, wait=False)

    def goto(self, p, R, speed=0.07):
        """Joint-space move to a collision-free IK solution of a pose."""
        _, q, ep, eo = self.solve(p, R)
        log("goto", p.round(3), "ik err", ep.round(4), eo.round(3))
        yield from self.follow(q, speed=speed)

    def follow(self, q_goal, speed=0.06, lin=0.4, wait=True):
        """Straight Cartesian path to the pose of q_goal, staying on q_goal's IK branch."""
        start = self.cmd.copy()
        p0, R0 = self.fk(start)
        p1, R1 = self.fk(q_goal)
        rv = rot_vec(R1 @ R0.T)
        n = max(1, int(np.ceil(max(np.abs(q_goal - start).max() / speed,
                                    np.linalg.norm(p1 - p0) / (lin * 0.04)))))
        for k in range(1, n + 1):
            s = k / n
            q = q_goal
            if k < n:
                q, _, _ = self.ik(p0 + (p1 - p0) * s, rot_exp(rv * s) @ R0,
                                  start + (q_goal - start) * s, 10)
            self.cmd = self.cmd + np.clip(q - self.cmd, -0.08, 0.08)
            yield self.action()
        yield from self.move_joints(q_goal, wait=wait)

    def plan_carry(self):
        """Joint goal that holds the cube level a little above the destination."""
        d = self.block(self.dest)
        b = self.block(self.target)
        ps, Rs = self.pose()
        Rb = quat_mat(self.obs["blocks"][self.target]["quat"])
        tilt = tilt_fix(Rb)
        if np.linalg.norm(tilt) > 0.9:
            tilt *= 0.9 / np.linalg.norm(tilt)
        dR = rot_exp(tilt)
        rel = dR @ (ps - b)          # site relative to the leveled cube
        Rl = dR @ Rs
        goal = d + np.array([0, 0, 2 * self.H + 0.04])
        yaw_now = np.arctan2(Rl[1, 0], Rl[0, 0])
        cands = []
        for psi in np.radians([15, 0, 30, -15, 45, -30, 60, -45, 75, -60]):
            turn = (psi - yaw_now + np.pi) % (2 * np.pi) - np.pi
            cands.append((0.15 * abs(psi - np.radians(15)) + 0.2 * abs(turn), turn))
        cands.sort()
        best = None
        for pre, turn in cands:
            if best is not None and pre > best[0]:
                break
            Rz = rot_exp(UP * turn)
            p = goal + Rz @ rel
            R = Rz @ Rl
            _, q, ep, eo = self.solve(p, R)
            _, q2, ep2, eo2 = self.solve(p - 0.04 * UP, R)
            cost = pre + 30 * (ep + ep2) + 3 * (eo + eo2)
            cost += 1.0 * bool(self.collisions(q, ignore=("block_" + self.target,)))
            cost += 1.0 * bool(self.collisions(q2, ignore=("block_" + self.target, "block_" + self.dest)))
            if best is None or cost < best[0]:
                best = (cost, q, turn)
        log("carry turn %.0f cost %.2f" % (np.degrees(best[2]), best[0]))
        return best[1]

    def place(self):
        """Carry the held cube onto the destination, closed loop on the cube poses."""
        H = self.H
        yield from self.lift_to(self.table + 0.12)
        if not self.held():
            return False
        # carry: the cube's yaw on the stack is free, so turn the hand to a comfortable pose
        q = self.plan_carry()
        yield from self.follow(q, speed=0.05, lin=0.35)
        for stage, (lift, speed) in enumerate([(0.04, 0.15), (0.0, 0.1)]):
            if not self.held():
                return False
            d = self.block(self.dest)
            b = self.block(self.target)
            ps, Rs = self.pose()
            goal = d + np.array([0, 0, 2 * H + lift - (0.002 if lift == 0 else 0.0)])
            Rb = quat_mat(self.obs["blocks"][self.target]["quat"])
            # also level the cube on the destination
            tilt = tilt_fix(Rb)
            if np.linalg.norm(tilt) > 0.9:
                tilt *= 0.9 / np.linalg.norm(tilt)
            for scale in (1.0, 0.5, 0.0):
                dR = rot_exp(scale * tilt)
                p_new = goal + dR @ (ps - b)
                R_new = dR @ Rs
                _, q, ep, eo = self.solve(p_new, R_new)
                if ep < 0.01 and eo < 0.15:
                    break
            pc, Rc = self.fk(self.cmd)
            # express the goal relative to the command so tracking bias cancels
            p_cmd = p_new + (pc - ps)
            R_cmd = R_new @ Rs.T @ Rc
            yield from self.move_line(p_cmd, R_cmd, speed=speed)
            log("place stage", stage, "cube err", (self.block(self.target) - goal).round(4),
                "tilt", np.degrees(np.linalg.norm(tilt_fix(quat_mat(self.obs["blocks"][self.target]["quat"])))).round(1),
                "t", round(self.obs["t"], 2))
        # fine adjustment at the bottom if needed
        for _ in range(2):
            d = self.block(self.dest)
            b = self.block(self.target)
            err = d + np.array([0, 0, 2 * H]) - b
            if np.linalg.norm(err[:2]) < 0.008 and b[2] - d[2] < 2 * H + 0.004:
                break
            if not self.held():
                break
            pc, Rc = self.fk(self.cmd)
            if np.linalg.norm(err[:2]) >= 0.012:
                yield from self.move_line(pc + 0.015 * UP, Rc, speed=0.1)
                pc, Rc = self.fk(self.cmd)
                err = self.block(self.dest) + np.array([0, 0, 2 * H + 0.015]) - self.block(self.target)
                yield from self.move_line(pc + err, Rc, speed=0.06)
                pc, Rc = self.fk(self.cmd)
                err = self.block(self.dest) + np.array([0, 0, 2 * H - 0.002]) - self.block(self.target)
            yield from self.move_line(pc + err, Rc, speed=0.05)
        # release and lift straight up
        yield from self.ramp_closure(0.0, 0.5)
        yield from self.wait(max_s=1.2, min_steps=5)
        pc, Rc = self.fk(self.cmd)
        yield from self.move_line(pc + 0.09 * UP, Rc, speed=0.12)
        yield from self.wait(max_s=0.8, min_steps=10)
        return True

    def stacked(self):
        b, d = self.block(self.target), self.block(self.dest)
        return np.linalg.norm(b[:2] - d[:2]) < 0.02 and abs(b[2] - d[2] - 2 * self.H) < 0.01

    def _script(self):
        yield from self.probe()
        self.estimate = self.offset.copy()
        attempt = 0
        while True:
            if self.stacked() and self.closure < 0.05:
                # done; make sure the hand is clear of the stack
                pc, Rc = self.fk(self.cmd)
                if np.linalg.norm(pc - self.block(self.target)) < 0.09:
                    yield from self.move_line(pc + 0.08 * UP, Rc, speed=0.12)
                for _ in range(25):
                    yield self.action()
                continue
            if not self.on_table(self.block(self.target)):
                yield self.action()
                continue
            # repeated failures: the offset estimate may be wrong, try alternatives
            alt = (attempt % 8) // 2
            est = self.estimate
            if alt == 0 or alt == 3:
                self.offset = est.copy()
            elif np.abs(est).max() > 0:
                self.offset = np.zeros(7)
            else:
                self.offset = np.zeros(7)
                self.offset[0] = np.radians(8.0 if alt == 1 else -8.0)
            yield from self.pick(attempt)
            if self.held():
                log("holding after attempt", attempt, "t", round(self.obs["t"], 2))
                ok = yield from self.place()
                if ok and self.stacked():
                    continue
                log("place failed", ok, "t", round(self.obs["t"], 2))
                attempt = 0 if ok else attempt + 1
            else:
                log("grasp failed, attempt", attempt, "t", round(self.obs["t"], 2), self.block(self.target).round(3))
                attempt += 1
            # open and get clear before trying again
            yield from self.ramp_closure(0.0, 0.3)
            yield from self.wait(max_s=0.8, min_steps=4)
            pc, Rc = self.fk(self.cmd)
            yield from self.move_line(np.r_[pc[:2], max(pc[2] + 0.06, self.table + 0.14)], Rc,
                                      speed=0.2, wait=False)

    # ------------------------------------------------------------------ main
    def act(self, obs):
        self.obs = obs
        q = obs["qpos"][:7].copy()
        self.qmin = q if self.qmin is None else np.minimum(self.qmin, q)
        self.qmax = q if self.qmax is None else np.maximum(self.qmax, q)
        self.watch_hand()
        try:
            a = next(self.gen)
        except StopIteration:
            a = self.action()
        return a
