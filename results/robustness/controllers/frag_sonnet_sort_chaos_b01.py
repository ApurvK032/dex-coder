
import numpy as np
import mujoco

FAULT_OFFSET = np.deg2rad(8.0)


def rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


R_DOWN = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # palm down, fingers +x


def grasp_R(psi):
    return rz(psi) @ R_DOWN


def rot_vec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)
    if s < 1e-9:
        return np.zeros(3)
    return v / s * a


def exp_rot(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Controller:
    GX, GZ, LAT = -0.008, 0.018, 0.0
    CLOSE_RATE = 1.3

    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        m = self.m = robot.model
        self.d = mujoco.MjData(m)
        self.d.qpos[:] = m.qpos0
        self.sid = m.site(robot.grasp_site).id
        self.qa = np.array(robot.arm_qpos_adr)
        self.da = np.array(robot.arm_dof_adr)
        self.ha = np.array(robot.hand_qpos_adr)
        self.lo = robot.arm_lower + 0.02
        self.hi = robot.arm_upper - 0.02
        act = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}
        ids = [act[m.joint(j).id] for j in robot.arm_joints]
        self.kp = np.array([m.actuator_gainprm[i, 0] for i in ids])
        self.kd = np.array([-m.actuator_biasprm[i, 2] for i in ids])
        # hand collision geometry (for the table touch calibration)
        self.hand_geoms = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if name.startswith("right_hand") and m.geom_contype[g]:
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = m.geom_dataid[g]
                    adr, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                    V = np.array(m.mesh_vert[adr:adr + n])
                else:
                    s = m.geom_size[g]
                    V = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) * s
                self.hand_geoms.append((g, name, V))
        self.b = 0.0              # shoulder pitch sensor offset (measured - true)
        self.limp = set()
        self.closure = 0.0
        self.sent = []
        self.delay = 0
        self.integ = np.zeros(7)
        self.q_des = None         # desired true arm angles
        self.cmd = None
        self.obs = None
        self.hand_q = np.zeros(7)
        self.nom = np.array([0.2, -0.5, 0.0, 0.2, -0.3, -0.3, 0.0])
        self.hi[1] = 0.0  # keep the upper arm off the torso
        self.gen = self.plan()
        self.started = False
        self.last_action = None

    # ------------------------------------------------------------ kinematics
    def fk(self, q):
        d = self.d
        d.qpos[self.qa] = q
        d.qpos[self.ha] = self.hand_q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def bias(self, q):
        d = self.d
        d.qpos[self.qa] = q
        d.qpos[self.ha] = self.hand_q
        d.qvel[:] = 0
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        mujoco.mj_comVel(self.m, d)
        out = np.zeros(self.m.nv)
        mujoco.mj_rne(self.m, d, 0, out)
        return out[self.da].copy()

    def ik(self, p, R, q0, wr=0.3, iters=80):
        m, d = self.m, self.d
        q = np.array(q0, float)
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        for it in range(iters):
            Pc, Rc = self.fk(q)
            ep = p - Pc
            er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 7e-4 and np.linalg.norm(er) < 0.01:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.da], wr * jr[:, self.da]])
            e = np.r_[ep, wr * er]
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            null = 0.05 * (self.nom - q)
            if iters < 50:  # path tracking: only a small posture drift per control step
                null = np.clip(null, -0.012, 0.012) if it == 0 else 0 * null
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ null
            n = np.abs(dq).max()
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q

    def ik_err(self, p, R, q):
        Pc, Rc = self.fk(q)
        return np.linalg.norm(p - Pc), np.linalg.norm(rot_vec(R @ Rc.T))

    def ik_best(self, p, R, q0, wr=0.3):
        best = None
        for s in (q0, self.nom, np.array([0, -0.3, 0, 0.3, 0, 0, 0.0]),
                  np.array([-0.3, -0.4, 0.2, 0.8, 0, 0, 0.0])):
            q = self.ik(p, R, s, wr=wr, iters=100)
            ep, er = self.ik_err(p, R, q)
            sc = ep + wr * 0.2 * er
            if best is None or sc < best[0]:
                best = (sc, q, ep, er)
            if sc < 0.004:
                break
        return best[1], best[2], best[3]

    # ------------------------------------------------------------ interface
    def q_true(self):
        q = np.array(self.obs["qpos"][:7], float)
        q[0] -= self.b
        return q

    def cube(self, name=None):
        return np.array(self.obs["blocks"][name or self.task["target"]]["pos"], float)

    def action(self):
        """command for the current q_des (gravity feed-forward, sensor frame)."""
        c = self.q_des + self.integ + self.bias(self.q_des) / self.kp
        c[0] += self.b
        prev = self.cmd
        c = prev + np.clip(c - prev, -0.078, 0.078)
        c = np.clip(c, self.r.arm_lower, self.r.arm_upper)
        self.cmd = c
        self.sent.append(c.copy())
        return np.r_[c, self.closure]

    def act(self, obs):
        self.obs = obs
        self.hand_q = np.array(obs["qpos"][7:14], float)
        if not self.started:
            self.started = True
            self.cmd = np.array(obs["arm_target"], float)
            self.q_des = np.array(obs["qpos"][:7], float)
        self.detect_delay()
        try:
            return next(self.gen)
        except StopIteration:
            self.gen = self.idle()
            return next(self.gen)

    def detect_delay(self):
        if len(self.sent) < 2:
            return
        at = np.array(self.obs["arm_target"], float)
        if np.abs(at - self.sent[-1]).max() < 2e-4:
            return
        for j in range(1, min(25, len(self.sent))):
            if np.abs(at - self.sent[-1 - j]).max() < 1e-5:
                if j > self.delay:
                    self.delay = j
                    print("command delay steps", j)
                return

    def idle(self):
        while True:
            yield self.action()

    # ------------------------------------------------------------ primitives
    def wait(self, n):
        for _ in range(n):
            yield self.action()

    def settle(self, maxsteps=25, vel=0.12, correct=True):
        still = 0
        errs = []
        for i in range(maxsteps + self.delay):
            yield self.action()
            errs.append(self.q_des - self.q_true())
            arrived = np.abs(np.array(self.obs["arm_target"]) - self.cmd).max() < 2e-3
            v = np.abs(np.array(self.obs["qvel"][:7])).max()
            still = still + 1 if (arrived and v < vel and i >= self.delay) else 0
            if still >= 3:
                break
        if correct and still >= 3:
            err = np.mean(errs[-3:], 0)  # average out sensor noise
            if 0.006 < np.abs(err).max() < 0.08:  # large errors mean contact
                self.integ = np.clip(self.integ + err, -0.08, 0.08)
                for _ in range(5 + self.delay):
                    yield self.action()

    def move_joint(self, q_goal, speed=1.3, hook=None):
        q0 = self.q_des.copy()
        T = max(np.abs(q_goal - q0).max() / speed * 1.3, 0.2)
        n = int(np.ceil(T / self.r.control_dt))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.q_des = q0 + s * (q_goal - q0)
            if hook:
                hook()
            yield self.action()

    def move_line(self, p, R=None, speed=0.25, wr=0.3, hook=None, stop=None):
        p0, R0 = self.fk(self.q_des)
        R = R0 if R is None else R
        w = rot_vec(R @ R0.T)
        T = max(np.linalg.norm(p - p0) / speed * 1.25, np.linalg.norm(w) / 1.5, 0.2)
        n = int(np.ceil(T / self.r.control_dt))
        q = self.q_des.copy()
        u = 0.0
        while u < 1.0:
            du = 1.0 / n
            for _ in range(3):
                un = min(1.0, u + du)
                s = un if stop is not None else un * un * (3 - 2 * un)
                qn = self.ik(p0 + s * (p - p0), exp_rot(s * w) @ R0, q, wr=wr, iters=25)
                if np.abs(qn - q).max() <= 0.065:
                    break
                du *= 0.5
            u, q = un, qn
            self.q_des = q
            if hook:
                hook()
            yield self.action()
            if stop is not None and stop():
                return

    def set_closure(self, target, rate):
        while abs(self.closure - target) > 1e-6:
            step = rate * self.r.control_dt
            self.closure += float(np.clip(target - self.closure, -step, step))
            yield self.action()

    # ------------------------------------------------------------ calibration
    def calibrate(self):
        psi = -0.5
        R = grasp_R(psi)
        hi = np.array([0.24, -0.40, 0.89])
        q_hi, ep, er = self.ik_best(hi, R, self.q_des)
        # finger check while travelling
        seen = {"n": 0, "done": False, "q": []}

        def hook():
            if seen["done"]:
                return
            self.closure = min(0.35, self.closure + 0.03)
            if abs(self.obs["closure"] - 0.35) < 0.01:
                seen["n"] += 1
                if seen["n"] >= 8:
                    seen["q"].append(self.hand_q.copy())
                if len(seen["q"]) >= 6:
                    self.check_fingers(np.mean(seen["q"], 0))
                    seen["done"] = True
                    self.closure = 0.0

        yield from self.move_joint(q_hi, speed=1.3, hook=hook)
        for _ in range(45):
            if seen["done"]:
                break
            hook()
            yield self.action()
        self.closure = 0.0
        yield from self.settle(30, correct=False)
        yield from self.touch_table(R, hi)

    def check_fingers(self, q):
        # expected at closure 0.35: index_0 / middle_0 about 1.05 rad
        if abs(q[3] - 1.05) > 0.45:
            self.limp.add("index")
        if abs(q[5] - 1.05) > 0.45:
            self.limp.add("middle")
        if self.limp:
            print("limp fingers", self.limp, np.round(q, 2))

    def min_z(self, q, hand_q):
        saved = self.hand_q
        self.hand_q = hand_q
        self.fk(q)
        self.hand_q = saved
        best = 10.0
        for g, name, V in self.hand_geoms:
            if any(f in name for f in self.limp):
                continue
            z = (V @ self.d.geom_xmat[g].reshape(3, 3)[2] + self.d.geom_xpos[g][2]).min()
            best = min(best, z)
        return best

    def solve_offset(self, qm, hq):
        """shoulder offset for which the lowest hand point is on the table."""
        bs = np.linspace(-0.2, 0.2, 41)
        zs = []
        for b in bs:
            q = qm.copy()
            q[0] -= b
            zs.append(self.min_z(q, hq) - self.r.table_height)
        cross = [bs[i] - zs[i] * (bs[i + 1] - bs[i]) / (zs[i + 1] - zs[i])
                 for i in range(len(bs) - 1) if zs[i] * zs[i + 1] <= 0 and zs[i] != zs[i + 1]]
        if not cross:
            return 0.0, False
        est = min(cross, key=abs)
        return est, abs(est) < 0.18

    def touch_table(self, R, hi):
        low = np.array([hi[0], hi[1], 0.75])
        start_target = np.array(self.obs["arm_target"], float)
        state = {"k": 0, "base": [], "hit": None, "hist": [], "qs": []}

        def stop():
            at = np.array(self.obs["arm_target"], float)
            if np.abs(at - start_target).max() < 0.004 and state["k"] == 0:
                return False
            state["k"] += 1
            q = self.q_true()
            tau = self.kp * (at - np.array(self.obs["qpos"][:7])) - self.kd * np.array(self.obs["qvel"][:7]) - self.bias(q)
            if state["k"] < 5:
                return False
            self.fk(q)
            jp = np.zeros((3, self.m.nv))
            mujoco.mj_jacSite(self.m, self.d, jp, None, self.sid)
            jz = jp[2, self.da]
            if len(state["base"]) < 8:
                state["base"].append(tau)
                return False
            F = -float(jz @ (tau - np.mean(state["base"], 0))) / float(jz @ jz)
            state["hist"].append(F)
            state["qs"].append(np.array(self.obs["qpos"][:7], float))
            noise = np.std([-float(jz @ (b - np.mean(state["base"], 0))) / float(jz @ jz) for b in state["base"]])
            thr = max(5.0, 2.0 * noise)
            h = state["hist"]
            if len(h) >= 4 and min(np.mean(h[-3:]), np.mean(h[-4:-1])) > thr:
                qm = np.mean(state["qs"][-2:], 0)
                est, valid = self.solve_offset(qm, self.hand_q)
                if valid:  # ignore spurious triggers that no plausible offset explains
                    state["hit"] = (est, F)
                    return True
            return False

        speed = 0.05 if self.delay == 0 else 0.035
        yield from self.move_line(low, R, speed=speed * 1.25, stop=stop)
        if state["hit"] is None:
            for _ in range(self.delay + 10):
                if stop():
                    break
                yield self.action()
        if state["hit"] is None:
            print("touch: no contact")
        else:
            est, F = state["hit"]
            snapped = est
            if abs(est) < 0.07:  # below 4 deg: healthy sensor
                snapped = 0.0
            elif abs(abs(est) - FAULT_OFFSET) < 0.06:
                snapped = np.sign(est) * FAULT_OFFSET
            print(f"touch: F={F:.1f} offset est {np.degrees(est):.2f} deg -> {np.degrees(snapped):.2f} t={self.obs['t']:.2f}")
            self.b = float(snapped)
        # retreat from the current true pose
        self.q_des = self.q_true()
        p, _ = self.fk(self.q_des)
        yield from self.move_line(np.array([p[0], p[1], 0.915]), R, speed=0.3)

    # ------------------------------------------------------------ task
    def choose_grasp(self, attempt):
        c = self.cube()
        yaw = float(self.obs["blocks"][self.task["target"]]["yaw"])
        others = [self.cube(n) for n in ("red", "green", "blue") if n != self.task["target"]]
        base = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        cands = []
        for k in (-1, 0, 1):
            psi = base + k * np.pi / 2
            if not -1.1 < psi < 1.45:
                continue
            R = grasp_R(psi)
            lat = 0.012 if "index" in self.limp else (-0.012 if "middle" in self.limp else self.LAT)
            site = c + self.GX * R[:, 0] + lat * R[:, 2]
            site[2] = max(c[2] + self.GZ, self.r.table_height + 0.033)
            pre = site + [0, 0, 0.085]
            q1, ep1, er1 = self.ik_best(pre, R, self.q_des)
            q2, ep2, er2 = self.ik_best(site, R, q1)
            cost = 60 * (ep2 + 0.5 * ep1) + 3 * (er2 + 0.3 * er1) + 0.15 * abs(psi - 0.1)
            for o in others:
                loc = rz(psi).T @ (o - c)
                x, y = loc[0], loc[1]
                if 0 < x < 0.15:  # finger side
                    cost += max(0, 0.085 - abs(y)) * 12 * (1 - x / 0.2)
                elif -0.12 < x <= 0:  # thumb side
                    cost += max(0, 0.075 - abs(y)) * 16
            cands.append((cost, psi, R, site, pre))
        cands.sort(key=lambda t: t[0])
        # after two failures try the other face alignment
        return cands[min(1, len(cands) - 1) if attempt % 4 >= 2 else 0]

    def pick(self, attempt):
        # vary the grasp point a little on retries
        self.GX, self.GZ = [(-0.008, 0.018), (-0.003, 0.018), (-0.008, 0.012), (-0.003, 0.023)][attempt % 4]
        cost, psi, R, site, pre = self.choose_grasp(attempt)
        p_now, _ = self.fk(self.q_des)
        # travel at a safe height
        safe = 0.915
        if p_now[2] < safe - 0.02:
            yield from self.move_line(np.array([p_now[0], p_now[1], safe]), speed=0.3)
        over = np.array([pre[0], pre[1], max(pre[2], 0.90)])
        yield from self.move_line(over, R, speed=0.4)
        yield from self.settle(20)
        yield from self.move_line(site, R, speed=0.16)
        yield from self.settle(30)
        # re-aim if the cube moved
        print(f"at grasp t={self.obs['t']:.2f} psi={psi:.2f} cost={cost:.2f} site-cube "
              f"{np.round(self.fk(self.q_true())[0] - self.cube(), 3)}")
        yield from self.set_closure(1.0, self.CLOSE_RATE)
        yield from self.wait(8)
        lift = np.array([site[0], site[1], 0.915])
        yield from self.move_line(lift, R, speed=0.2, wr=0.15)
        yield from self.settle(20)
        return R

    def holding(self):
        p, _ = self.fk(self.q_true())
        c = self.cube()
        return c[2] > 0.845 and np.linalg.norm(c - p) < 0.07

    def place(self):
        bx, by = self.r.bin_xy[self.task["destination"]]
        goal = np.array([bx, by, 0.925])
        p, R = self.fk(self.q_true())
        off = self.cube() - p
        # pick an orientation from which the bin is reachable
        psi_now = np.arctan2(R[1, 0], R[0, 0])
        best = None
        for psi in (psi_now, -0.35, 0.0, 0.3):
            Rn = grasp_R(psi)
            tgt = goal - Rn @ R.T @ off
            low = tgt - [0, 0, 0.065]
            q1, ep1, er1 = self.ik_best(tgt, Rn, self.q_des, wr=0.1)
            q2, ep2, er2 = self.ik_best(low, Rn, q1, wr=0.1)
            cost = 60 * (ep1 + ep2) + (er1 + er2) + 0.2 * abs(psi - psi_now)
            if best is None or cost < best[0]:
                best = (cost, Rn, tgt)
        _, Rn, tgt = best
        mid = 0.5 * (p + tgt)
        mid[2] = 0.93
        yield from self.move_line(mid, exp_rot(0.5 * rot_vec(Rn @ R.T)) @ R, speed=0.35, wr=0.1)
        yield from self.move_line(tgt, Rn, speed=0.35, wr=0.1)
        yield from self.settle(20)
        for height in (0.925, 0.86):
            for _ in range(2):
                if self.cube()[2] < 0.83 and height > 0.9:
                    return
                err = np.array([bx, by, height]) - self.cube()
                if np.linalg.norm(err[:2]) < 0.012 and abs(err[2]) < 0.012:
                    break
                if self.cube()[2] < 0.835:
                    break
                p_des, _ = self.fk(self.q_des)
                nxt = p_des + np.clip(err, -0.09, 0.09)
                yield from self.move_line(nxt, Rn, speed=0.14, wr=0.1)
                yield from self.settle(20)
        print(f"release t={self.obs['t']:.2f} cube-bin {np.round(self.cube() - [bx, by, 0.78], 3)}")
        yield from self.set_closure(0.0, 1.6)
        yield from self.wait(4)
        p, _ = self.fk(self.q_des)
        yield from self.move_line(np.array([p[0], p[1], 0.945]), Rn, speed=0.2, wr=0.1)

    def in_bin(self):
        bx, by = self.r.bin_xy[self.task["destination"]]
        c = self.cube()
        return abs(c[0] - bx) < 0.053 and abs(c[1] - by) < 0.053 and c[2] < 0.835

    def plan(self):
        yield self.action()
        yield from self.calibrate()
        attempt = 0
        while True:
            if self.in_bin():
                yield from self.wait(5)
                continue
            if self.closure > 0:
                yield from self.set_closure(0.0, 1.6)
            yield from self.pick(attempt)
            attempt += 1
            if not self.holding():
                print(f"grasp failed t={self.obs['t']:.2f} cube {np.round(self.cube(), 3)}")
                yield from self.set_closure(0.0, 1.3)
                p, _ = self.fk(self.q_des)
                yield from self.move_line(np.array([p[0], p[1], 0.93]), speed=0.2)
                continue
            yield from self.place()
            yield from self.wait(15 + self.delay)
            if not self.in_bin():
                print(f"not in bin t={self.obs['t']:.2f} cube {np.round(self.cube(), 3)}")
