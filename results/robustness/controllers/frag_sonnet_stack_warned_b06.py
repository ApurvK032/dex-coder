"""Pick-and-place (stack) controller with self-calibration for a possibly faulty G1 arm/hand.

1. Self test while moving: command latency, limp fingers.
2. Probe: touch the table to measure a shoulder-pitch sensor offset.
3. Top-down grasp, servo the *cube* (exact pose) onto the destination, release, verify, retry.
"""
import numpy as np
import mujoco

DT = 0.04


def rot_err(R_des, R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (R_des @ R.T).flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def rodrigues(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def grasp_R(h):
    """Palm down, fingers pointing at heading h."""
    x = np.array([np.cos(h), np.sin(h), 0.0])
    z = np.array([-np.sin(h), np.cos(h), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


class Controller:
    SKEW = 0.4
    XOFF = 0.005

    def __init__(self, robot, task):
        self.skew = 0.0
        self.xoff = 0.0
        self.r = robot
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.adr = np.array(robot.arm_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.lo = np.array(robot.arm_lower, float)
        self.hi = np.array(robot.arm_upper, float)
        self.cmd_lo = self.lo.copy()
        self.cmd_hi = self.hi.copy()
        self.free = np.ones(7)
        self.home = np.array(robot.home_arm)
        names = [self.m.actuator(i).name for i in range(self.m.nu)]
        ids = [names.index(j) for j in robot.arm_joints]
        self.kp = np.array([self.m.actuator_gainprm[i, 0] for i in ids])
        self.kd = np.array([-self.m.actuator_biasprm[i, 2] for i in ids])
        self.table = robot.table_height
        self.bins = [np.array(v) for v in robot.bin_xy.values()]
        self.hand_geoms = []
        for g in range(self.m.ngeom):
            b = self.m.body(self.m.geom_bodyid[g]).name
            if (b.startswith('right_hand') or b == 'right_wrist_yaw_link') and self.m.geom_contype[g] \
                    and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = self.m.geom_dataid[g]
                a0 = self.m.mesh_vertadr[mid]
                self.hand_geoms.append((g, self.m.mesh_vert[a0:a0 + self.m.mesh_vertnum[mid]].copy()))
        self.tname = task['target']
        self.dname = task['destination']
        self.off = np.zeros(7)          # sensor offset estimate (measured - true)
        self.hand_q = np.zeros(7)
        self.hist = []                  # sent commands
        self.integ = np.zeros(7)
        self.latency = 0
        self.lat_known = False
        self.fault = {'index': False, 'middle': False, 'thumb': False}
        self.zoff = 0.0
        self.closure = 0.0
        self.q_des = None
        self.p_des = None
        self.R_des = None
        self.vel = 0.0
        self.tries = 0
        self.probing = False
        self.gen = self.script()

    # ---------------- kinematics ----------------
    def fk(self, q_true):
        d = self.d
        d.qpos[self.adr] = q_true
        d.qpos[self.hadr] = self.hand_q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def jac(self):
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
        return jp[:, self.dadr], jr[:, self.dadr]

    def ik(self, p, R, q0, iters=8, posture=0.03):
        q = q0.copy()
        lo = self.lo - self.off
        hi = self.hi - self.off
        for _ in range(iters):
            pos, mat = self.fk(q)
            jp, jr = self.jac()
            J = np.vstack([jp, 0.3 * jr]) * self.free
            e = np.concatenate([p - pos, 0.3 * rot_err(R, mat)])
            n = np.linalg.norm(e)
            if n > 0.1:
                e *= 0.1 / n
            lam = 2e-5 + 0.02 * min(n, 0.1) ** 2
            dq = np.linalg.solve(J.T @ J + lam * np.eye(7), J.T @ e)
            N = np.eye(7) - np.linalg.pinv(J, rcond=1e-3) @ J
            dq += posture * N @ ((self.home - q) * self.free)
            m = np.abs(dq).max()
            if m > 0.3:
                dq *= 0.3 / m
            q = np.clip(q + dq * self.free, lo, hi)
        return q

    def ik_quality(self, p, R, q0):
        q = self.ik(p, R, q0, iters=60)
        pos, mat = self.fk(q)
        return q, np.linalg.norm(p - pos), np.linalg.norm(rot_err(R, mat))

    def self_collides(self, q_true):
        self.fk(q_true)
        mujoco.mj_collision(self.m, self.d)
        for i in range(self.d.ncon):
            ct = self.d.contact[i]
            b1 = self.m.body(self.m.geom_bodyid[ct.geom1]).name
            b2 = self.m.body(self.m.geom_bodyid[ct.geom2]).name
            if ('torso' in b1 and 'right_' in b2) or ('torso' in b2 and 'right_' in b1):
                return True
        return False

    def hand_zmin(self, q_true):
        self.fk(q_true)
        d = self.d
        z = 10.0
        for g, v in self.hand_geoms:
            z = min(z, (v @ d.geom_xmat[g].reshape(3, 3)[2]).min() + d.geom_xpos[g][2])
        return z

    # ---------------- motion primitives ----------------
    def step_toward(self, p, R, speed, wspeed=1.8, accel=0.9):
        """Advance the desired Cartesian pose toward (p,R); returns True when the path is finished."""
        dp = p - self.p_des
        dist = np.linalg.norm(dp)
        w = rot_err(R, self.R_des)
        ang = np.linalg.norm(w)
        self.vel = min(speed, self.vel + accel * DT, np.sqrt(2 * accel * dist) + 0.01)
        frac = 1.0
        if dist > 1e-9:
            frac = min(frac, self.vel * DT / dist)
        if ang > 1e-9:
            frac = min(frac, wspeed * DT / ang)
        p_new = self.p_des + frac * dp
        R_new = rodrigues(frac * w) @ self.R_des
        q = self.ik(p_new, R_new, self.q_des, iters=4)
        big = np.abs(q - self.q_des).max()
        if big > 0.07:
            q = self.q_des + (q - self.q_des) * 0.07 / big
        self.q_des = q
        self.p_des = p_new
        self.R_des = R_new
        return frac >= 1.0

    def settled(self, obs, tol, vtol=0.1):
        return (np.abs(obs['qpos'][:7] - self.off - self.q_des).max() < tol
                and np.abs(obs['qvel'][:7]).max() < vtol)

    def move(self, p, R, speed=0.25, settle=1.0, tol=0.012):
        """Move to a pose and wait until the arm is (measurably) there."""
        self.vel = 0.0
        waited = 0.0
        lag = self.latency * DT
        while True:
            done = self.step_toward(p, R, speed)
            obs = yield
            if done:
                waited += DT
                if (waited > lag and self.settled(obs, tol)) or waited > settle + lag:
                    return

    def wait(self, t):
        for _ in range(int(round(t / DT))):
            yield

    def ramp_closure(self, target, dur):
        start = self.closure
        n = max(1, int(round(dur / DT)))
        for i in range(n):
            self.closure = start + (target - start) * (i + 1) / n
            yield

    def true_pose(self, obs):
        return self.fk(obs['qpos'][:7] - self.off)

    # ---------------- planning ----------------
    def pref_heading(self, y):
        return float(np.clip(0.15 + (y + 0.2) * 3.0, -0.3, 0.8))

    def choose_heading(self, obs, tpos, tyaw, dpos):
        cands = []
        others = [b['pos'] for n, b in obs['blocks'].items() if n != self.tname]
        start = np.clip(self.home, self.lo - self.off, self.hi - self.off)
        best_aligned = 99.0
        for k, turn in [(k, turn) for turn in (0.0, -0.4, 0.4) for k in range(-4, 5)]:
            if turn and best_aligned < 3.0:
                break       # a face-aligned grasp is fine; otherwise also try turned ones
            h = tyaw + k * np.pi / 2 + self.skew + turn
            h = (h + np.pi) % (2 * np.pi) - np.pi
            if not -1.6 < h < 1.75 or any(abs(h - c[1]) < 0.1 for c in cands):
                continue
            R = grasp_R(h)
            x, z = R[:, 0], R[:, 2]
            p = tpos + z * self.zoff - x * self.xoff
            q1, e1, a1 = self.ik_quality(p + [0, 0, 0.008], R, start)
            q2, e2, a2 = self.ik_quality(p + [0, 0, 0.11], R, q1)
            cost = 300 * (e1 + e2) + 8 * (a1 + a2)
            cost += 0.4 * abs(h - self.pref_heading(tpos[1]))
            cost += 4.0 * sum(self.self_collides(q) for q in (q1, q2))
            # clearance from other cubes for thumb (behind) and closing fingers (ahead)
            for o in others:
                if abs(o[2] - tpos[2]) > 0.03:
                    continue
                for reach, side in ((-0.05, 0.0), (0.06, 0.028), (0.06, -0.028), (0.08, 0.028), (0.08, -0.028),
                                    (0.098, 0.028), (0.098, -0.028)):
                    gap = np.linalg.norm((p + reach * x + side * z - o)[:2])
                    if gap < 0.05:
                        cost += 1.5 + 100 * (0.05 - gap)
            margin = np.minimum(q1 - (self.lo - self.off), (self.hi - self.off) - q1)[self.free > 0].min()
            if margin < 0.1:
                cost += 0.5
            # closing fingers must not reach into a bin
            if any(np.abs((p + reach * x + side * z)[:2] - b).max() < 0.077
                   for b in self.bins for reach in (0.06, 0.08, 0.098) for side in (-0.028, 0.028)):
                cost += 6.0
            if turn:
                cost += 1.5
            else:
                best_aligned = min(best_aligned, cost)
            cands.append((cost, h))
        cands.sort()
        return cands

    @staticmethod
    def level_R(h, u):
        """Hand orientation with heading h, tilted so that the held cube's up axis u (hand frame) is vertical."""
        R = grasp_R(h)
        up = R @ u
        axis = np.cross(up, [0, 0, 1.0])
        s = np.linalg.norm(axis)
        if s < 0.02:
            return R
        return rodrigues(axis / s * min(0.35, np.arcsin(min(1, s)))) @ R

    def choose_place(self, obs, h_grasp):
        """Heading for setting the cube down: its yaw does not matter, so pick a comfortable one."""
        T = obs['blocks'][self.tname]
        D = obs['blocks'][self.dname]['pos']
        pos, mat = self.true_pose(obs)
        rel = mat.T @ (T['pos'] - pos)
        u = self.cube_up(T, mat)
        pref = self.pref_heading(D[1])
        best = None
        for h in (h_grasp, pref, pref - 0.4, pref + 0.4, 0.5 * (pref + h_grasp), pref - 0.8):
            R = self.level_R(h, u)
            q = self.q_des
            cost = 0.3 * abs(h - pref) + 0.15 * abs(h - h_grasp)
            for hz in (0.09, 0.05):
                q, e, a = self.ik_quality(D + [0, 0, hz] - R @ rel, R, q)
                cost += 300 * e + 8 * a + 4.0 * self.self_collides(q)
                margin = np.minimum(q - (self.lo - self.off), (self.hi - self.off) - q)[self.free > 0].min()
                cost += max(0.0, 0.15 - margin) * 5
            if best is None or cost < best[0]:
                best = (cost, h)
        return best[1]

    @staticmethod
    def cube_up(T, mat):
        """The cube's most vertical face normal, in the hand frame."""
        Rc = np.zeros(9)
        mujoco.mju_quat2Mat(Rc, np.asarray(T['quat'], float))
        Rc = Rc.reshape(3, 3)
        i = int(np.argmax(np.abs(Rc[2])))
        return mat.T @ (Rc[:, i] * np.sign(Rc[2, i]))

    # ---------------- probing ----------------
    def probe_spot(self, obs):
        blocks = [b['pos'][:2] for b in obs['blocks'].values()]
        t = obs['blocks'][self.tname]['pos'][:2]
        home_xy = self.p_des[:2]
        cands = []
        for x in (0.26, 0.29, 0.24, 0.32):
            for y in np.arange(-0.4, 0.03, 0.04):
                h = self.pref_heading(y)
                u = np.array([np.cos(h), np.sin(h)])
                p = np.array([x, y])
                thumb = p - 0.047 * u
                clear = min(np.linalg.norm(thumb - b) for b in blocks)
                if clear < 0.085 or thumb[0] < 0.195:
                    continue
                # keep the whole hand away from the bins
                if any(np.abs(p + s * u - b).max() < 0.075 for b in self.bins for s in (-0.047, 0.0, 0.06, 0.11)):
                    continue
                cost = np.linalg.norm(p - t) + 0.5 * np.linalg.norm(p - home_xy) + max(0, 0.11 - clear) * 3
                cands.append((cost, x, y, h))
        cands.sort()
        for cost, x, y, h in cands:
            R = grasp_R(h)
            q1, e1, a1 = self.ik_quality(np.array([x, y, self.table + 0.02]), R, self.home)
            q2, e2, a2 = self.ik_quality(np.array([x, y, self.table + 0.13]), R, q1)
            if e1 + e2 > 0.01 or a1 + a2 > 0.1 or self.self_collides(q1) or self.self_collides(q2):
                continue
            return np.array([x, y]), R
        return np.array([0.24, -0.3]), grasp_R(-0.1)

    def contact_force(self, obs):
        """Vertical external force on the hand estimated from the servo errors (N)."""
        self.fk(obs['qpos'][:7] - self.off)
        self.d.qvel[:] = 0
        mujoco.mj_comVel(self.m, self.d)
        bias = np.zeros(self.m.nv)
        mujoco.mj_rne(self.m, self.d, 0, bias)
        jp, _ = self.jac()
        jz = jp[2] * self.free
        tau_act = self.kp * (obs['arm_target'] - obs['qpos'][:7]) - self.kd * obs['qvel'][:7]
        return float(jz @ (bias[self.dadr] - tau_act) / (jz @ jz))

    def solve_offset(self, q_meas, level):
        """Shoulder-pitch offset that puts the lowest point of the hand at height `level`."""
        e0 = np.r_[1.0, np.zeros(6)]
        delta = 0.0
        for _ in range(10):
            f0 = self.hand_zmin(q_meas - delta * e0) - level
            f1 = self.hand_zmin(q_meas - (delta + 0.01) * e0) - level
            s = (f1 - f0) / 0.01
            if abs(s) < 1e-3:
                break
            delta = float(np.clip(delta - f0 / s, -0.3, 0.3))
        return delta

    def check_stuck(self, obs):
        err = np.abs(obs['qpos'][:7] - self.off - self.q_des)
        stuck = (err > 0.2) & (np.abs(obs['qvel'][:7]) < 0.05)
        for i in np.where(stuck)[0]:
            self.free[i] = 0.0
            self.lo[i] = self.hi[i] = obs['qpos'][i]
            self.q_des[i] = obs['qpos'][i] - self.off[i]
            self.integ[i] = 0.0
            print('joint', i, 'seems stuck')
        return stuck.any()

    def probe(self, obs, spot, R):
        high = np.array([spot[0], spot[1], self.table + 0.115])
        yield from self.move(high, R, speed=0.4, settle=0.6, tol=0.02)
        obs = yield
        if self.check_stuck(obs):
            self.p_des, self.R_des = self.fk(self.q_des)
            yield from self.move(high, R, speed=0.3, settle=0.8, tol=0.02)
        z = high[2]
        forces = []
        hits = 0
        base = None
        start_blocks = {n: b['pos'].copy() for n, b in obs['blocks'].items()}
        self.vel = 0.0
        self.probing = True
        touched = False
        obs = yield
        n = 0
        while z > self.table - 0.045:
            expected = self.hand_zmin(obs['qpos'][:7] - self.off)
            slow = 0.045 if self.latency < 3 else 0.025
            vz = slow if expected < self.table + 0.06 else 0.05
            z -= vz * DT
            self.step_toward(np.array([spot[0], spot[1], z]), R, 0.2)
            obs = yield
            n += 1
            if n <= 6 + self.latency:
                continue
            f = self.contact_force(obs)
            if base is None:
                forces.append(f)
                if len(forces) >= 6:
                    base = np.median(forces)
            else:
                hits = hits + 1 if (f - base > 7.0 and expected < self.table + 0.07) else 0
                base += 0.05 * np.clip(f - base, -1.0, 1.0)
                if hits >= 3:
                    touched = True
                    break
        delta = 0.0
        if touched:
            # hold where the arm is now and measure the pose
            self.q_des = obs['arm_target'] - self.integ - self.off
            self.p_des, _ = self.fk(self.q_des)
            self.vel = 0
            yield from self.wait(self.latency * DT + 0.16)
            obs = yield
            samples = []
            for _ in range(3):
                moved = any(np.linalg.norm(obs['blocks'][k]['pos'] - p) > 0.003 for k, p in start_blocks.items())
                level = self.table + (0.05 if moved else 0.0) - 0.0005
                samples.append(self.solve_offset(obs['qpos'][:7].copy(), level))
                obs = yield
            delta = float(np.median(samples))
            print('probe contact t=%.2f delta_deg=%.2f' % (obs['t'], np.degrees(delta)))
            if abs(delta) < 0.02 or abs(delta) > 0.22:
                delta = 0.0
        else:
            print('probe: no contact down to', z)
        # apply the offset: keep the same joint commands, re-expressed in true coordinates
        new_off = np.zeros(7)
        new_off[0] = delta
        q_sensor = self.q_des + self.off
        self.off = new_off
        self.q_des = q_sensor - self.off
        self.p_des, self.R_des = self.fk(self.q_des)
        self.probing = False
        up = self.p_des.copy()
        up[2] = self.table + 0.125
        yield from self.move(up, self.R_des, speed=0.3, settle=0.0, tol=0.03)

    # ---------------- task script ----------------
    def script(self):
        obs = yield
        # ---- self test (latency, limp fingers) while travelling to the probe spot
        spot, pR = self.probe_spot(obs)
        goal = np.array([spot[0], spot[1], self.table + 0.115])
        print('probe spot', np.round(spot, 3))
        self.closure = 0.75
        self.vel = 0.0
        first_exec = None
        closed_q = None
        for n_sent in range(1, 61):
            self.step_toward(goal, pR, 0.35)
            obs = yield
            if first_exec is None and obs['closure'] > 0.5:
                first_exec = n_sent
                self.latency = max(0, first_exec - 1)
                self.lat_known = True
            if first_exec is not None and n_sent >= first_exec + 13:
                break
        closed_q = obs['qpos'][7:].copy()
        self.closure = 0.0
        for _ in range(self.latency + 13):
            self.step_toward(goal, pR, 0.35)
            obs = yield
        open_q = obs['qpos'][7:].copy()
        # hand joints: thumb0,1,2, index0,1, middle0,1
        for name, idx in (('index', [3, 4]), ('middle', [5, 6])):
            if np.abs(closed_q[idx] - [1.5, 0.4]).max() > 0.35 or np.abs(open_q[idx]).max() > 0.35:
                self.fault[name] = True
        if abs(closed_q[1] + 0.12) > 0.25 or abs(closed_q[2] + 0.2) > 0.25 or abs(open_q[1] - 0.25) > 0.25:
            self.fault['thumb'] = True
        if self.fault['index'] != self.fault['middle']:
            # two-point pinch: turn the hand so thumb -> working finger is square to a cube face
            sgn = 1.0 if self.fault['index'] else -1.0
            self.zoff = sgn * 0.013
            self.skew = sgn * self.SKEW
            self.xoff = self.XOFF
        print('latency', self.latency, 'faults', [k for k, v in self.fault.items() if v])

        yield from self.probe(obs, spot, pR)

        while True:
            yield from self.pick_and_place()
            # verify
            yield from self.wait(0.6 + self.latency * DT)
            obs = yield
            while True:
                t = obs['blocks'][self.tname]['pos']
                d = obs['blocks'][self.dname]['pos']
                if not (np.linalg.norm(t[:2] - d[:2]) < 0.024 and abs(t[2] - d[2] - 0.05) < 0.012):
                    break
                self.closure = 0.0
                obs = yield
            self.tries += 1
            print('verify failed t=%.2f, retry' % obs['t'])

    def pick_and_place(self):
        obs = yield
        T = obs['blocks'][self.tname]
        D = obs['blocks'][self.dname]
        tpos = T['pos'].copy()
        cands = self.choose_heading(obs, tpos, T['yaw'], D['pos'].copy())
        h = cands[(self.tries // 2) % len(cands)][1] if cands else 0.0
        R = grasp_R(h)
        shift = R[:, 2] * self.zoff - R[:, 0] * self.xoff
        base = tpos + shift
        print('pick t=%.2f heading=%.0f cube=%s' % (obs['t'], np.degrees(h), np.round(tpos, 3)))
        self.closure = 0.0
        cur = self.p_des.copy()
        if cur[2] < self.table + 0.11:
            yield from self.move(np.array([cur[0], cur[1], self.table + 0.125]), self.R_des, speed=0.3, settle=0.0)
        yield from self.move(base + [0, 0, 0.1], R, speed=0.4, settle=0.5, tol=0.015)
        obs = yield
        tpos = obs['blocks'][self.tname]['pos'].copy()
        base = tpos + shift
        yield from self.move(base + [0, 0, 0.05], R, speed=0.25, settle=0.4, tol=0.01)
        yield from self.move(base + [0, 0, 0.007], R, speed=0.1, settle=0.6, tol=0.007)
        obs = yield
        if obs['blocks'][self.tname]['pos'][2] < self.table:
            return
        yield from self.ramp_closure(0.45, 0.28)
        yield from self.ramp_closure(1.0, 0.44)
        yield from self.wait(0.24)
        obs = yield
        start_z = obs['blocks'][self.tname]['pos'][2]
        yield from self.move(self.p_des + [0, 0, 0.1], R, speed=0.18, settle=0.4, tol=0.02)
        obs = yield
        T = obs['blocks'][self.tname]
        pos, mat0 = self.true_pose(obs)
        if T['pos'][2] < start_z + 0.045 or np.linalg.norm(T['pos'] - pos) > 0.08:
            print('grasp failed t=%.2f cube=%s site=%s' % (obs['t'], np.round(T['pos'], 3), np.round(pos, 3)))
            self.tries += 1
            yield from self.ramp_closure(0.0, 0.3)
            yield from self.move(self.p_des + [0, 0, 0.03], R, speed=0.2, settle=0.0)
            return
        # ---- carry: servo the cube itself above the destination
        up_axis = mat0 @ self.cube_up(T, mat0)
        if np.arccos(min(1.0, up_axis[2])) > 0.4:
            # crooked grasp: put it back and take it again
            print('crooked grasp t=%.2f' % obs['t'])
            self.tries += 1
            yield from self.move(self.p_des - [0, 0, 0.08], R, speed=0.15, settle=0.2, tol=0.02)
            yield from self.ramp_closure(0.0, 0.5)
            yield from self.move(self.p_des + [0, 0, 0.1], R, speed=0.15, settle=0.0)
            return
        h2 = self.choose_place(obs, h)
        if not (yield from self.servo_cube(h2, 0.085, speed=0.3, tol_xy=0.009, tol_z=0.015, tmax=3.5)):
            return
        if not (yield from self.servo_cube(h2, 0.062, speed=0.1, tol_xy=0.006, tol_z=0.007, tmax=2.0)):
            return
        if not (yield from self.servo_cube(h2, 0.0495, speed=0.05, tol_xy=0.005, tol_z=0.003, tmax=1.5, touch=True)):
            return
        yield from self.ramp_closure(0.5, 0.28)
        yield from self.ramp_closure(0.0, 0.48)
        yield from self.wait(0.12)
        p = self.p_des.copy()
        yield from self.move(p + [0, 0, 0.05], self.R_des, speed=0.1, settle=0.0)
        yield from self.move(p + [0, 0, 0.1], self.R_des, speed=0.2, settle=0.0)

    def servo_cube(self, h, height, speed, tol_xy, tol_z, tmax, touch=False):
        obs = yield
        t0 = obs['t']
        self.vel = 0.0
        good = 0
        rel = None
        u = None
        while True:
            T = obs['blocks'][self.tname]
            D = obs['blocks'][self.dname]
            pos, mat = self.true_pose(obs)
            r = mat.T @ (T['pos'] - pos)       # cube in hand frame
            rel = r if rel is None else rel + 0.4 * (r - rel)
            if np.linalg.norm(T['pos'] - pos) > 0.09 or T['pos'][2] < self.table:
                print('lost cube t=%.2f' % obs['t'])
                self.tries += 1
                self.closure = 0.0
                return False
            # level the cube: rotate hand so the cube's most vertical axis becomes vertical
            uu = self.cube_up(T, mat)
            u = uu if u is None else u + 0.2 * (uu - u)
            s = np.linalg.norm((mat @ uu)[:2])
            R_goal = self.level_R(h, u / np.linalg.norm(u))
            goal_cube = D['pos'] + np.array([0, 0, height])
            goal = goal_cube - R_goal @ rel
            err = goal_cube - T['pos']
            exy = np.linalg.norm(err[:2])
            # do not descend until roughly above the destination
            if height < 0.08 and exy > 0.02:
                goal[2] = max(goal[2], self.p_des[2])
            if height >= 0.08 and exy > 0.08:
                goal[2] = max(goal[2], D['pos'][2] + 0.11 - (R_goal @ rel)[2])
            self.step_toward(goal, R_goal, speed, wspeed=1.2)
            good = good + 1 if (exy < tol_xy and abs(err[2]) < tol_z and s < 0.1
                                and np.linalg.norm(T['linvel']) < 0.04) else 0
            if good >= 3:
                return True
            if touch and exy < 0.01 and T['pos'][2] - D['pos'][2] < 0.0505:
                return True
            if obs['t'] - t0 > tmax + self.latency * DT * 2:
                print('servo timeout t=%.2f h=%.3f exy=%.3f ez=%.3f tilt=%.2f' % (obs['t'], height, exy, err[2], s))
                return True
            obs = yield

    # ---------------- main ----------------
    def act(self, obs):
        self.hand_q = np.array(obs['qpos'][7:], float)
        if self.q_des is None:
            self.q_des = np.array(obs['arm_target'], float)
            self.p_des, self.R_des = self.fk(self.q_des)
            next(self.gen)
        self.gen.send(obs)
        # integral correction of steady tracking error
        L = self.latency
        if self.lat_known and not self.probing and len(self.hist) > L:
            err = self.hist[-1 - L] - (obs['qpos'][:7] - self.off)
            if np.abs(obs['qvel'][:7]).max() < 0.25:
                gain = 0.12 / (1 + 0.3 * L)
                self.integ = np.clip(self.integ + gain * np.clip(err, -0.03, 0.03), -0.12, 0.12) * self.free
        cmd = np.clip(self.q_des + self.off + self.integ, self.cmd_lo, self.cmd_hi)
        self.hist.append(self.q_des.copy())
        return np.r_[cmd, self.closure]
