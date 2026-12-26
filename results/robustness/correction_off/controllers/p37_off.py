import numpy as np
import mujoco
UP = np.array([0.0, 0.0, 1.0])
HOME_YAW = -0.35

def Rtop(yaw, tilt=0.0):
    c, s = (np.cos(yaw), np.sin(yaw))
    ct, st = (np.cos(tilt), np.sin(tilt))
    x = np.array([c * ct, s * ct, -st])
    y = np.array([-c * st, -s * st, -ct])
    return np.column_stack([x, y, np.cross(x, y)])

def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi

def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v

def expmap(v):
    a = np.linalg.norm(v)
    if a < 1e-09:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K

class Controller:

    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site('grasp_site').id
        self.off = np.zeros(7)
        self.cmd = None
        self.cl = 0.0
        self.limp = None
        self.delay = 0
        self._first_change = None
        self._k = 0
        self.meshes = []
        for g in range(self.m.ngeom):
            name = self.m.body(self.m.geom_bodyid[g]).name
            if ('right_hand' in name or 'right_wrist' in name) and self.m.geom_contype[g] and (self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH):
                mid = self.m.geom_dataid[g]
                a, n = (self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid])
                self.meshes.append((g, np.array(self.m.mesh_vert[a:a + n], dtype=float)))
        self.gen = self.policy()
        next(self.gen)

    def fk(self, q):
        self.d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return (self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy())

    def ik(self, pos, R, q0, iters=80):
        q = q0.copy()
        lo, hi = (self.r.arm_lower - self.off, self.r.arm_upper - self.off)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            eo = 0.5 * sum((np.cross(Rc[:, k], R[:, k]) for k in range(3)))
            if np.linalg.norm(ep) < 0.0003 and np.linalg.norm(eo) < 0.003:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.r.arm_dof_adr], 0.3 * jr[:, self.r.arm_dof_adr]])
            dq = J.T @ np.linalg.solve(J @ J.T + 0.0001 * np.eye(6), np.r_[ep, 0.3 * eo])
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        p, Rc = self.fk(q)
        eo = 0.5 * sum((np.cross(Rc[:, k], R[:, k]) for k in range(3)))
        return (q, np.linalg.norm(pos - p), np.linalg.norm(eo))

    def hand_minz(self, q):
        self.d.qpos[self.r.hand_qpos_adr] = self.obs['qpos'][7:14]
        self.fk(q)
        z = 1000000000.0
        for g, V in self.meshes:
            row = self.d.geom_xmat[g].reshape(3, 3)[2]
            z = min(z, float((V @ row).min() + self.d.geom_xpos[g][2]))
        return z

    def measured(self):
        return self.fk(self.obs['qpos'][:7] - self.off)

    def cube(self, which='target'):
        return self.obs['blocks'][self.task[which]]['pos']

    def act(self, obs):
        if self.cmd is None:
            self.d.qpos[:] = obs['kin'].qpos
            self.cmd = np.array(obs['arm_target'], float)
            self.start_target = self.cmd.copy()
        if self._first_change is not None and self.delay == 0:
            if np.abs(obs['arm_target'] - self.start_target).max() > 1e-06:
                self.delay = max(self._k - self._first_change - 1, 0)
                if self.delay == 0:
                    self.delay = -1
        a = self.gen.send(obs)
        if self._first_change is None and np.abs(a[:7] - self.start_target).max() > 1e-06:
            self._first_change = self._k
        self._k += 1
        return a

    def tick(self):
        self.obs = (yield np.r_[self.cmd, self.cl])

    def wait(self, n):
        for _ in range(n):
            yield from self.tick()

    def settle(self, max_t=0.8, tol=0.007):
        t0 = self.obs['t']
        lag = max(self.delay, 0) * self.r.control_dt
        while True:
            yield from self.tick()
            o = self.obs
            if np.abs(o['qpos'][:7] - self.cmd).max() < tol and np.abs(o['qvel'][:7]).max() < 0.12 and (np.abs(o['arm_target'] - self.cmd).max() < 0.0001) and (abs(o['closure'] - self.cl) < 0.01):
                return
            if o['t'] - t0 > max_t + lag:
                return

    def move(self, pos, R, speed=0.012, closure=None, settle=True):
        q = self.cmd - self.off
        p0, R0 = self.fk(q)
        dr = rotvec(R @ R0.T)
        n = int(np.ceil(max(np.linalg.norm(pos - p0) / speed, np.linalg.norm(dr) / 0.08, 1)))
        path, ok, qs = ([], True, q)
        for i in range(1, n + 1):
            s = i / n
            qs, ep, eo = self.ik(p0 + s * (pos - p0), expmap(s * dr) @ R0, qs, iters=80 if i == n else 25)
            ok = ok and ep < 0.012 and (eo < 0.2)
            path.append(qs)
        if not ok or ep > 0.004 or eo > 0.05:
            qg, ep2, eo2 = self.ik(pos, R, self.r.home_arm - self.off, iters=200)
            if ep2 < 0.008 and eo2 < 0.08:
                k = int(np.ceil(max(np.abs(qg - q).max() / min(0.06, 4 * speed), 1)))
                path = [q + i / k * (qg - q) for i in range(1, k + 1)]
        for q in path:
            tgt = np.clip(q + self.off, self.r.arm_lower, self.r.arm_upper)
            for _ in range(60):
                self.cmd = self.cmd + np.clip(tgt - self.cmd, -0.075, 0.075)
                if closure is not None:
                    self.cl += float(np.clip(closure - self.cl, -0.05, 0.05))
                yield from self.tick()
                if np.abs(tgt - self.cmd).max() < 1e-06:
                    break
        if closure is not None:
            while abs(self.cl - closure) > 1e-06:
                self.cl += float(np.clip(closure - self.cl, -0.05, 0.05))
                yield from self.tick()
        if settle:
            yield from self.settle()

    def set_closure(self, c, rate, hold):
        while abs(self.cl - c) > 1e-06:
            self.cl += float(np.clip(c - self.cl, -rate, rate))
            yield from self.tick()
        for _ in range(40):
            if abs(self.obs['closure'] - c) < 0.01:
                break
            yield from self.tick()
        yield from self.wait(hold)

    def probe_spot(self):
        blocks = [b['pos'][:2] for b in self.obs['blocks'].values()]
        bins = [np.array(v) for v in self.r.bin_xy.values()]
        target = self.cube()[:2]
        R = Rtop(HOME_YAW)
        best = None
        for x in np.arange(0.235, 0.37, 0.022):
            for y in np.arange(-0.42, 0.04, 0.025):
                p = np.array([x, y])
                pts = [p + R[:2, 0] * s for s in (-0.07, -0.03, 0.02, 0.07, 0.11)]
                clear_b = min((np.linalg.norm(pt + [dx, 0] - b) for pt in pts for b in blocks for dx in (-0.03, 0.0, 0.03)))
                clear_n = min((np.linalg.norm(pt - b) for pt in pts for b in bins))
                score = 40 * max(0, 0.085 - clear_b) + 40 * max(0, 0.11 - clear_n) + 0.3 * np.linalg.norm(p - target)
                if best is not None and score >= best[0]:
                    continue
                q = self.r.home_arm.copy()
                for z in (0.93, 0.87, 0.81, 0.76):
                    q, ep, eo = self.ik(np.array([x, y, z]), R, q)
                    score += 30 * max(0, ep - 0.003) + 3 * max(0, eo - 0.03)
                if best is None or score < best[0]:
                    best = (score, p)
        return (best[1], R)

    def calibrate(self):
        p, R = self.probe_spot()
        h = self.r.table_height
        yield from self.move(np.array([p[0], p[1], h + 0.17]), R, speed=0.015, closure=0.3, settle=False)
        yield from self.set_closure(0.3, 0.05, 3)
        yield from self.settle()
        idx = abs(self.obs['qpos'][10])
        mid = abs(self.obs['qpos'][12])
        if idx < 0.35 * mid:
            self.limp = 'index'
        elif mid < 0.35 * idx:
            self.limp = 'middle'
        o = (yield from self.probe(p, R, 0.095))
        if o is not None and abs(o) > 0.035:
            self.off = np.eye(7)[0] * float(np.clip(o, -0.2, 0.2))
            yield from self.move(np.array([p[0], p[1], h + 0.075]), R, speed=0.012)
            o2 = (yield from self.probe(p, R, 0.065))
            if o2 is not None and abs(o2) < 0.22:
                self.off = np.eye(7)[0] * (o2 if abs(o2) > 0.035 else 0.0)
            elif abs(o) > 0.22:
                self.off = np.zeros(7)
        yield from self.move(np.array([p[0], p[1], h + 0.14]), R, speed=0.015, settle=False)

    def probe(self, p, R, start):
        h = self.r.table_height
        yield from self.move(np.array([p[0], p[1], h + start]), R, speed=0.012, closure=0.0)
        step = 0.003 if self.delay <= 0 else 0.002
        q = self.cmd - self.off
        z = h + start
        hits = 0
        contact = None
        thumb0 = self.obs['qpos'][7:10].copy()
        start_blocks = [b['pos'].copy() for b in self.obs['blocks'].values()]

        def touching():
            gap = self.hand_minz(self.obs['qpos'][:7] - self.off) - self.hand_minz(self.obs['arm_target'] - self.off)
            return gap > 0.0045 or np.abs(self.obs['qpos'][7:10] - thumb0).max() > 0.022
        while z > h - 0.045 and contact is None:
            z -= step
            q, _, _ = self.ik(np.array([p[0], p[1], z]), R, q, iters=20)
            self.cmd = self.cmd + np.clip(q + self.off - self.cmd, -0.075, 0.075)
            yield from self.tick()
            hits = hits + 1 if touching() else 0
            if hits >= 2:
                contact = self.obs['qpos'][:7].copy()
        if contact is None and self.delay > 0:
            for _ in range(self.delay + 3):
                yield from self.tick()
                if touching():
                    contact = self.obs['qpos'][:7].copy()
                    break
        if contact is None:
            print('probe: no contact')
            return None
        if any((np.linalg.norm(b['pos'] - s) > 0.01 for b, s in zip(self.obs['blocks'].values(), start_blocks))):
            print('probe: touched a cube')
            return None
        f = lambda o: self.hand_minz(contact - o * np.eye(7)[0]) - h
        o = 0.0
        for _ in range(8):
            slope = (f(o + 0.01) - f(o - 0.01)) / 0.02
            if abs(slope) < 0.05:
                break
            o = float(np.clip(o - f(o) / slope, -0.3, 0.3))
        if abs(o) > 0.035:
            o -= 0.007
        print('probe: shoulder offset %.4f rad, limp=%s delay=%d t=%.1f' % (o, self.limp, self.delay, self.obs['t']))
        return o

    def grasp_params(self, attempt):
        if self.limp == 'index':
            lst = [(-0.009, 0.016, 0.009), (-0.012, 0.016, 0.012), (-0.004, 0.022, 0.006), (0.0, 0.012, 0.012)]
        elif self.limp == 'middle':
            lst = [(-0.009, -0.016, 0.009), (-0.012, -0.016, 0.012), (-0.004, -0.022, 0.006), (0.0, -0.012, 0.012)]
        else:
            lst = [(-0.012, -0.002, 0.01), (-0.008, -0.002, 0.003), (-0.016, 0.0, 0.008), (-0.008, 0.011, 0.005)]
        return lst[attempt % len(lst)]

    def choose_grasp(self, attempt):
        blocks = self.obs['blocks']
        b = blocks[self.task['target']]
        others = [v['pos'] for k, v in blocks.items() if k != self.task['target']]
        dest = blocks[self.task['destination']]['pos']
        ox, oz, dz = self.grasp_params(attempt)
        cands = []
        for k in range(-4, 5):
            yaw = b['yaw'] + k * np.pi / 2
            if not -2.9 < yaw < 2.9:
                continue
            for tilt in (0.0, 0.3, -0.3):
                R = Rtop(yaw, tilt)
                Rf = Rtop(yaw)
                pos = b['pos'] + Rf[:, 0] * ox + Rf[:, 2] * oz + UP * dz
                pen = 0.15 * abs(wrap(yaw - HOME_YAW)) + 1.5 * abs(tilt) + (2.0 if tilt < 0 else 0.0)
                for op in others:
                    rel = Rf.T @ (op - b['pos'])
                    if abs(op[2] - b['pos'][2]) < 0.04 and -0.11 < rel[0] < 0.1 and (abs(rel[2]) < 0.085):
                        pen += 2.0 + 20 * (0.085 - abs(rel[2]))
                        if rel[0] > 0.05 and tilt > 0:
                            pen -= 0.7
                q = self.r.home_arm - self.off
                q, ep, eo = self.ik(pos + UP * 0.09, R, q, iters=150)
                pen += 100 * max(0, ep - 0.004) + 8 * max(0, eo - 0.03)
                q, ep, eo = self.ik(pos, R, q, iters=150)
                pen += 200 * max(0, ep - 0.003) + 10 * max(0, eo - 0.03)
                _, ep, eo = self.ik(pos + UP * 0.13, R, q, iters=80)
                pen += 50 * max(0, ep - 0.01) + 4 * max(0, eo - 0.08)
                _, ep, eo = self.ik(dest + UP * 0.06, R, q, iters=80)
                pen += 10 * max(0, ep - 0.02)
                cands.append((pen, yaw, pos, R))
        cands.sort(key=lambda c: c[0])
        if attempt >= 3:
            other = [c for c in cands if abs(wrap(c[1] - cands[0][1])) > 0.3 and c[0] < cands[0][0] + 3]
            if other and attempt % 2 == 1:
                return other[0]
        return cands[0]

    def pick(self, attempt):
        h = self.r.table_height
        p, R = self.fk(self.cmd - self.off)
        if p[2] < h + 0.12:
            yield from self.move(np.array([p[0], p[1], h + 0.14]), R, speed=0.012, closure=0.0, settle=False)
        if self.cl > 0:
            yield from self.set_closure(0.0, 0.05, 2)
        pen, yaw, pos, R = self.choose_grasp(attempt)
        yield from self.move(pos + UP * 0.09, R, speed=0.015)
        ox, oz, dz = self.grasp_params(attempt)
        Rf = Rtop(yaw)
        pos = self.cube() + Rf[:, 0] * ox + Rf[:, 2] * oz + UP * dz
        yield from self.move(pos + UP * 0.05, R, speed=0.012, settle=False)
        yield from self.move(pos, R, speed=0.007)
        yield from self.set_closure(1.0, 0.045, 7)
        yield from self.move(pos + UP * 0.05, R, speed=0.006, settle=False)
        yield from self.move(pos + UP * 0.13, R, speed=0.01)
        if self.holding():
            return True
        if self.cube()[2] > h + 0.05:
            yield from self.move(pos + UP * 0.004, R, speed=0.007)
        return False

    def holding(self):
        b = self.cube()
        gp, _ = self.measured()
        return b[2] > self.r.table_height + 0.065 and np.linalg.norm(b - gp) < 0.045

    def level_error(self):
        M = np.zeros(9)
        mujoco.mju_quat2Mat(M, np.array(self.obs['blocks'][self.task['target']]['quat'], float))
        M = M.reshape(3, 3)
        k = int(np.argmax(np.abs(M[2])))
        a = M[:, k] * np.sign(M[2, k])
        axis = np.cross(a, UP)
        s = np.linalg.norm(axis)
        if s < 1e-06:
            return np.zeros(3)
        return axis / s * np.arcsin(min(s, 1.0))

    def reachable(self, pos, R):
        _, ep, eo = self.ik(pos, R, self.cmd - self.off, iters=80)
        return ep < 0.004 and eo < 0.04

    def lost(self):
        c = self.cube()
        return c[2] < self.r.table_height + 0.045 or np.linalg.norm(c - self.measured()[0]) > 0.07

    def place(self):
        gp, Rm = self.measured()
        cube = self.cube()
        dest = self.cube('destination').copy()
        best = None
        for dy in (0, 0.4, -0.4, 0.8, -0.8, 1.3, -1.3, 2.0, -2.0):
            R = expmap(UP * dy) @ Rm
            rel = Rm.T @ (cube - gp)
            goal = dest + UP * 0.052 - R @ rel
            q, ep, eo = self.ik(goal + UP * 0.07, R, self.r.home_arm - self.off, iters=150)
            _, ep2, eo2 = self.ik(goal, R, q, iters=150)
            pen = 0.1 * abs(dy) + 100 * max(0, max(ep, ep2) - 0.004) + 8 * max(0, max(eo, eo2) - 0.04)
            if best is None or pen < best[0]:
                best = (pen, R)
            if pen < 0.05:
                break
        R = best[1]
        corr = np.zeros(3)
        rel_local = Rm.T @ (cube - gp)
        yield from self.move(dest + UP * 0.12 - R @ rel_local, R, speed=0.01)
        if self.lost():
            return
        stages = [(0.085, 2), (0.063, 2), (0.0505, 3)]
        for i, (height, iters) in enumerate(stages):
            for it in range(iters):
                tgt = self.cube('destination') + UP * height
                gp, Rm = self.measured()
                rel_local = Rm.T @ (self.cube() - gp)
                lv = self.level_error()
                if i < 2 and 0.08 < np.linalg.norm(lv) < 0.9:
                    for frac in (0.9, 0.5):
                        R2 = expmap(frac * lv) @ R
                        if self.reachable(tgt - R2 @ rel_local + corr, R2):
                            R = R2
                            break
                goal = tgt - R @ rel_local + corr
                yield from self.move(goal, R, speed=0.012 if i == 0 and it == 0 else 0.005)
                tgt = self.cube('destination') + UP * height
                err = tgt - self.cube()
                if np.linalg.norm(err) > 0.09:
                    return
                if np.linalg.norm(err[:2]) < 0.005 and abs(err[2]) < 0.004:
                    break
                corr = np.clip(corr + 0.8 * err, -0.04, 0.04)
        yield from self.wait(3)
        yield from self.set_closure(0.0, 0.04, 4)
        p, R = self.fk(self.cmd - self.off)
        yield from self.move(p + UP * 0.05, R, speed=0.006, settle=False)
        yield from self.move(p + UP * 0.11, R, speed=0.012)

    def stacked(self):
        c, d = (self.cube(), self.cube('destination'))
        return np.linalg.norm(c[:2] - d[:2]) < 0.019 and abs(c[2] - d[2] - 0.05) < 0.009 and (d[2] < self.r.table_height + 0.04)

    def policy(self):
        self.obs = (yield)
        yield from self.calibrate()
        attempt = 0
        while True:
            if self.stacked() and self.cl < 0.05:
                yield from self.wait(10)
                if self.stacked():
                    yield from self.wait(5)
                    continue
            ok = (yield from self.pick(attempt))
            print('pick', attempt, ok, 't=%.1f' % self.obs['t'])
            if ok:
                yield from self.place()
                print('placed', self.stacked(), 't=%.1f' % self.obs['t'])
            attempt += 1


# ---- added by the study: the estimate of the sensor error always reads zero ----
def _always_zero(self):
    return np.zeros(7)


Controller.off = property(_always_zero, lambda self, value: None)


# ---- added by the study: the program's own prints are silenced, the largest correction so far is printed ----
import builtins as _builtins
_Program = Controller


def print(*args, **kwargs):
    pass


class Controller(_Program):
    _largest = -1.0

    def act(self, obs):
        action = super().act(obs)
        now = float(np.degrees(np.max(np.abs(np.asarray(self.off, dtype=float)))))
        if now > self._largest + 0.005:
            self._largest = now
            _builtins.print("CORRECTION %.2f" % now)
        return action
