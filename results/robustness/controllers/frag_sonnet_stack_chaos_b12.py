import numpy as np
import mujoco

DOWN = np.array([0.0, 0.0, -1.0])
DT = 0.04


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def hand_R(psi):
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    return np.column_stack([x, DOWN, np.cross(x, DOWN)])


def rotvec(R):
    """rotation matrix -> rotation vector"""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def expm(v):
    th = np.linalg.norm(v)
    if th < 1e-9:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def quat_R(q):
    m = np.zeros(9)
    q = np.asarray(q, float)
    mujoco.mju_quat2Mat(m, q / np.linalg.norm(q))
    return m.reshape(3, 3)


class Controller:
    # grasp geometry (tuned in simulation)
    GX = 0.013    # cube centre along site x at grasp
    GZ = 0.003    # cube centre along site z (healthy hand)
    GY = 0.008    # site height above cube centre
    CL = 0.95     # closure when holding

    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.dc = mujoco.MjData(self.m)
        self.failed_psi = []
        self.gx = self.GX
        self.site = self.m.site(robot.grasp_site).id
        self.adr = np.array(robot.arm_qpos_adr)
        self.dof = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower) + 0.01
        self.hi = np.array(robot.arm_upper) - 0.01
        self.hi[1] = -0.04          # shoulder roll: keep the upper arm off the torso
        self.home = np.array(robot.home_arm, float)
        self.table = robot.table_height
        self.h = robot.block_half_size
        self.obs = None
        self.off = np.zeros(7)      # true joint angle = reading + off
        self.q_ref = None           # last commanded arm target (reading frame)
        self.c_ref = 0.0
        self.lag = 0.0              # measured command latency (s)
        self.hist = []
        self.gen = None
        self.dz_side = 0.0          # cube position along site z (finger side axis)
        self.phase = "start"

    # ------------------------------------------------------------ interface
    def act(self, obs):
        self.obs = obs
        self.hist.append({k: (np.array(v["pos"], float), np.array(v["quat"], float))
                          for k, v in obs["blocks"].items()})
        self.hist = self.hist[-5:]
        if self.gen is None:
            self.q0 = np.array(obs["qpos"][:7], float)
            off = self.home - self.q0
            self.off = np.where(np.abs(off) > 0.035, off, 0.0)
            self.q_ref = np.array(obs["arm_target"], float)
            if np.any(self.off):
                print("joint offsets detected", np.round(self.off, 3))
            self.t_first_cmd = None
            self.gen = self.run()
        # latency measurement
        if self.t_first_cmd is not None and self.lag_open:
            if np.max(np.abs(np.array(obs["qpos"][:7]) - self.q0)) > 0.02:
                self.lag = max(0.0, obs["t"] - self.t_first_cmd - 2 * DT)
                self.lag_open = False
                if self.lag > 0.1:
                    print("command lag", round(self.lag, 2))
        a = next(self.gen)
        if self.t_first_cmd is None and np.max(np.abs(a[:7] - self.q0)) > 0.02:
            self.t_first_cmd = obs["t"]
            self.lag_open = True
        return a

    def action(self):
        return np.r_[self.q_ref, self.c_ref]

    # ------------------------------------------------------------ kinematics
    def fk(self, q_true):
        self.d.qpos[self.adr] = q_true
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return (self.d.site_xpos[self.site].copy(),
                self.d.site_xmat[self.site].reshape(3, 3).copy())

    def ik(self, p, R, q0, iters=12):
        q = q0.copy()
        lo, hi = self.lo, self.hi
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            cp, cR = self.fk(q)
            ep = p - cp
            eo = rotvec(R @ cR.T)
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(eo) < 3e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            A = np.vstack([jp[:, self.dof], 0.25 * jr[:, self.dof]])
            e = np.r_[ep, 0.25 * eo]
            Ai = A.T @ np.linalg.inv(A @ A.T + 2e-5 * np.eye(6))
            dq = Ai @ e + (np.eye(7) - Ai @ A) @ (0.05 * (self.home - q))
            q = np.clip(q + np.clip(dq, -0.25, 0.25), lo, hi)
        cp, cR = self.fk(q)
        err = np.linalg.norm(p - cp) + 0.2 * np.linalg.norm(rotvec(R @ cR.T))
        return q, err

    def q_true_ref(self):
        return self.q_ref + self.off

    def meas_site(self):
        """grasp site pose from measured joints (offset corrected)"""
        return self.fk(np.array(self.obs["qpos"][:7]) + self.off)

    def block(self, name, n=5):
        """cube pose filtered over recent frames (frames that moved are dropped)"""
        last = self.hist[-1][name][0]
        rec = [h[name] for h in self.hist[-n:]
               if np.linalg.norm(h[name][0] - last) < 0.012]
        pos = np.mean([r[0] for r in rec], axis=0)
        U, _, Vt = np.linalg.svd(np.sum([quat_R(r[1]) for r in rec], axis=0))
        return pos, U @ Vt

    # ------------------------------------------------------------ motions
    def step_to(self, q_cmd):
        self.q_ref = self.q_ref + np.clip(q_cmd - self.q_ref, -0.078, 0.078)

    def move(self, p1, R1, speed=0.25, tmin=0.3, closure=None):
        p0, R0 = self.fk(self.q_true_ref())
        w = rotvec(R1 @ R0.T)
        T = max(np.linalg.norm(p1 - p0) / speed * 1.3, np.linalg.norm(w) / 1.2, tmin)
        n = int(np.ceil(T / DT))
        q = self.q_true_ref()
        c0 = self.c_ref
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            q, _ = self.ik(p0 + s * (p1 - p0), expm(s * w) @ R0, q, 6 if i < n else 40)
            self.step_to(q - self.off)
            if closure is not None:
                self.c_ref = c0 + (closure - c0) * s
            yield self.action()
        while np.max(np.abs(q - self.off - self.q_ref)) > 1e-4:
            self.step_to(q - self.off)
            yield self.action()

    def move_joint(self, q_true, speed=1.1, closure=None):
        q0 = self.q_ref.copy()
        q1 = q_true - self.off
        T = max(np.max(np.abs(q1 - q0)) / speed * 1.4, 0.4)
        n = int(np.ceil(T / DT))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            self.step_to(q0 + s * (q1 - q0))
            if closure is not None:
                self.c_ref = closure
            yield self.action()

    def settle(self, timeout=1.0, min_t=0.08):
        t0 = self.obs["t"]
        good = 0
        recent = []
        while True:
            yield self.action()
            t = self.obs["t"] - t0
            recent = (recent + [np.array(self.obs["qpos"][:7])])[-3:]
            e = np.max(np.abs(np.mean(recent, axis=0) - self.q_ref))
            v = np.max(np.abs(self.obs["qvel"][:7]))
            good = good + 1 if (e < 0.006 and v < 0.05) else 0
            if t >= min_t and good >= 2:
                break
            if t >= timeout + self.lag:
                break

    def wait(self, dur):
        for _ in range(int(np.ceil(dur / DT))):
            yield self.action()

    def ramp_closure(self, c, dur):
        c0 = self.c_ref
        n = max(1, int(round(dur / DT)))
        for i in range(1, n + 1):
            self.c_ref = c0 + (c - c0) * i / n
            yield self.action()

    # ------------------------------------------------------------ planning
    def grasp_pose(self, cpos, psi):
        R = hand_R(psi)
        dz = self.dz_side if self.dz_side != 0 else self.GZ
        p = cpos - R[:, 2] * dz - R[:, 0] * self.gx
        p[2] = max(cpos[2] + self.GY, self.table + self.GY + 0.024)
        return p, R


    def plan_grasp(self, name, others, attempt):
        cpos, cR = self.block(name)
        # yaw of a horizontal cube face normal
        i = int(np.argmin(np.abs(cR[2, :])))
        yaw = np.arctan2(cR[1, i], cR[0, i])
        seeds = [self.home, self.home + np.array([0, -0.5, 0.5, 0, 0, 0, 0])]
        q_now = self.q_true_ref()
        cands = []
        for k, gx in [(k, gx) for k in range(4) for gx in (self.GX, -0.004)]:
            psi = (yaw + k * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
            self.gx = gx
            p, R = self.grasp_pose(cpos, psi)
            best = None
            for seed in seeds:
                q_g, e_g = self.ik(p, R, np.clip(seed, self.lo, self.hi), 60)
                q_h, e_h = self.ik(p + [0, 0, 0.09], R, q_g, 40)
                cost = 300 * (e_g + e_h)
                margin = np.min(np.minimum(q_g - self.lo, self.hi - q_g))
                cost += max(0, 0.25 - margin) * 2
                cost += 0.15 * np.linalg.norm(q_h - self.home)
                if cost < 9:
                    # where the straight descent from the hover pose actually ends up
                    q_d, e_d = q_h, 0.0
                    for f in np.linspace(0.85, 0.0, 7):
                        q_d, e_d = self.ik(p + [0, 0, 0.09 * f], R, q_d, 8)
                        if f < 0.6:
                            cost += 1.0 * self.collides(q_d, target=name)
                    cost += 300 * e_d
                    cost += 6 * self.collides(q_g, target=name) + 6 * self.collides(q_h)
                    if attempt == 0:
                        cost += 3 * any(self.collides(q_now + s * (q_h - q_now))
                                        for s in (0.3, 0.5, 0.7, 0.85))
                if best is None or cost < best[0]:
                    best = (cost, psi, q_h, e_g + e_h)
            cost = best[0] + self.clearance_cost(p, R, others)
            cost += 0.4 if gx != self.GX else 0.0
            # avoid repeating an orientation that already failed
            cost += 1.5 * sum(np.cos(psi - f) > 0.9 for f in self.failed_psi)
            cands.append((cost,) + best[1:] + (gx,))
        cands.sort(key=lambda c: c[0])
        self.gx = cands[0][4]
        return cands[0][:4]

    def collides(self, q_true, target=None):
        """would the arm / hand touch anything (torso, table, bins, cubes) at q_true?"""
        d = self.dc
        d.qpos[:] = self.obs["kin"].qpos
        d.qpos[self.adr] = q_true
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        mujoco.mj_collision(self.m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > 0.001:
                continue
            names = [self.m.body(self.m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)]
            arm = [("right_" in n and "hip" not in n and "knee" not in n and "ankle" not in n)
                   for n in names]
            if arm[0] == arm[1]:
                continue
            other = names[1] if arm[0] else names[0]
            if target is not None and target in other:
                continue
            return True
        return False

    def clearance_cost(self, p, R, others):
        """penalise other cubes under the thumb or inside the finger sweep"""
        cost = 0.0
        x = R[:2, 0] / np.linalg.norm(R[:2, 0])
        z = np.array([-x[1], x[0]])
        for o in others:
            op = self.block(o)[0]
            if op[2] > self.table + 0.12:
                continue
            rel = op[:2] - p[:2]
            a, b = rel @ x, rel @ z
            # finger sweep: x in [0.03, 0.125], |z| < 0.07
            depth = min(0.125 - a, a - 0.02, 0.072 - abs(b))
            if depth > 0:
                cost += 0.5 + 40 * min(depth, 0.04)
            # thumb: reaches x = -0.06, a neighbour closer than -0.096 is hit
            depth = min(a + 0.1, -0.02 - a, 0.052 - abs(b))
            if depth > 0:
                cost += 0.5 + 120 * min(depth, 0.04)
        # curling fingers must not land on a bin wall
        reach = self.robot.bin_inner_half_size + self.robot.bin_wall_thickness + 0.008
        for a in (0.06, 0.08, 0.1):
            for b in (-0.03, 0.03):
                pt = p[:2] + a * x + b * z
                if any(np.max(np.abs(pt - np.array(c))) < reach
                       for c in self.robot.bin_xy.values()):
                    cost += 0.6
        return cost

    # ------------------------------------------------------------ task
    def placed(self, a, b):
        pa = self.block(a)[0]
        pb = self.block(b)[0]
        return (np.linalg.norm(pa[:2] - pb[:2]) < 0.019
                and abs(pa[2] - pb[2] - 2 * self.h) < 0.008)

    def holding(self, name):
        cpos = self.block(name, 1)[0]
        sp, _ = self.meas_site()
        return np.linalg.norm(cpos - sp) < 0.075 + (0.1 if self.lag > 0.1 else 0)

    def run(self):
        target = self.task["target"]
        dest = self.task["destination"]
        others = [n for n in ("red", "green", "blue") if n != target]
        attempt = 0
        while True:
            if self.placed(target, dest):
                self.c_ref = 0.0
                yield self.action()
                continue
            yield from self.attempt(target, dest, others, attempt)
            attempt += 1

    def check_fingers(self):
        hq = np.array(self.obs["qpos"][7:])
        index = abs(hq[3])
        middle = abs(hq[5])
        if index < 0.12 and middle > 0.25:
            self.dz_side = -0.012
            print("index finger appears limp")
        elif middle < 0.12 and index > 0.25:
            self.dz_side = 0.012
            print("middle finger appears limp")

    def attempt(self, target, dest, others, attempt):
        # ---- approach
        self.phase = "approach"
        if self.c_ref > 0.2:
            yield from self.ramp_closure(0.0, 0.2)
        cost, psi, q_h, err = self.plan_grasp(target, others, attempt)
        cpos = self.block(target)[0]
        probe = attempt == 0
        p_g, R = self.grasp_pose(cpos, psi)
        p_h = p_g + [0, 0, 0.09]
        sp, _ = self.fk(self.q_true_ref())
        if attempt == 0:
            yield from self.move_joint(q_h, closure=0.17)
        else:
            if sp[2] < self.table + 0.17:
                _, R_now = self.fk(self.q_true_ref())
                yield from self.move(np.array([sp[0], sp[1], self.table + 0.17]), R_now, 0.25)
            yield from self.move(p_h, R, 0.3)
        yield from self.settle()
        if probe:
            yield from self.wait(0.12)
            self.check_fingers()
        cpos = self.block(target)[0]
        p_g, R = self.grasp_pose(cpos, psi)
        yield from self.move(p_g + [0, 0, 0.09], R, 0.2, 0.2, closure=0.0)
        yield from self.settle(0.6)
        # ---- descend
        self.phase = "descend"
        cpos = self.block(target)[0]
        p_g, R = self.grasp_pose(cpos, psi)
        yield from self.move(p_g, R, 0.14)
        yield from self.settle(0.8)
        # ---- close
        self.phase = "close"
        yield from self.ramp_closure(0.5, 0.32)
        yield from self.ramp_closure(self.CL, 0.3)
        yield from self.wait(0.25 + self.lag)
        # ---- lift
        self.phase = "lift"
        sp, R_now = self.fk(self.q_true_ref())
        z_carry = max(self.block(dest)[0][2] + 2 * self.h + 0.055, self.table + 0.135)
        cz = self.block(target)[0][2]
        yield from self.move(sp + [0, 0, z_carry - cz], R_now, 0.17)
        yield from self.settle(0.5)
        if self.block(target)[0][2] < self.table + 0.06 or not self.holding(target):
            print("grasp failed, attempt", attempt)
            self.failed_psi.append(psi)
            yield from self.ramp_closure(0.0, 0.3)
            yield from self.wait(self.lag)
            return
        # ---- transport and place
        self.phase = "transport"
        dyaw = self.choose_dyaw(target, dest, z_carry)
        stages = [(None, 0.28), (0.028, 0.14), (0.001, 0.08), (0.001, 0.06)]
        for k, (gap, speed) in enumerate(stages):
            if not self.holding(target):
                print("lost cube in transport", attempt)
                return
            dpos = self.block(dest)[0]
            goal_c = dpos + [0, 0, 2 * self.h + (gap if gap is not None else 0)]
            if gap is None:
                goal_c[2] = z_carry
            cpos, cR = self.block(target)
            sp, sR = self.meas_site()
            R_rel = sR.T @ cR
            p_rel = sR.T @ (cpos - sp)
            # flatten the held cube
            i = int(np.argmax(np.abs(cR[2, :])))
            up = cR[:, i] * np.sign(cR[2, i])
            axis = np.cross(up, [0, 0, 1.0])
            s = np.linalg.norm(axis)
            flat = expm(axis / s * np.arcsin(min(s, 1.0))) @ cR if s > 1e-6 else cR
            Rc = rz(dyaw) @ flat
            dyaw = 0.0
            Rs = Rc @ R_rel.T
            ps = goal_c - Rs @ p_rel
            if k == 3:
                e = cpos - goal_c
                if np.linalg.norm(e[:2]) < 0.005 and e[2] < 0.004:
                    break
            yield from self.move(ps, Rs, speed, 0.2)
            yield from self.settle(0.8)
        # ---- release
        self.phase = "release"
        yield from self.ramp_closure(0.22, 0.12)
        yield from self.wait(0.24 + self.lag)
        self.phase = "retract"
        sp, R_now = self.fk(self.q_true_ref())
        yield from self.move(sp + [0, 0, 0.075], R_now, 0.12)
        yield from self.ramp_closure(0.0, 0.2)
        yield from self.wait(0.8 + self.lag)

    def choose_dyaw(self, target, dest, z_carry):
        """yaw change for placing that keeps the arm comfortable"""
        cpos = self.block(target)[0]
        sp, sR = self.meas_site()
        dpos = self.block(dest)[0]
        best = None
        for deg in (0, -15, 15, -30, 30, -45, 45, -60, 60, -90, 90):
            Rz = rz(np.radians(deg))
            Rs = Rz @ sR
            ps = dpos + [0, 0, 2 * self.h] + Rz @ (sp - cpos)
            q, e = self.ik(ps, Rs, self.q_true_ref(), 60)
            _, e2 = self.ik(ps + [0, 0, 0.04], Rs, q, 40)
            margin = np.min(np.minimum(q - self.lo, self.hi - q))
            cost = 300 * (e + e2) + max(0, 0.2 - margin) * 3 + abs(deg) / 120
            if cost < 9:
                q_mid, e_mid = self.ik(0.5 * (ps + sp) + [0, 0, 0.02], expm(0.5 * np.radians(deg) * np.array([0, 0, 1.0])) @ sR, self.q_true_ref(), 60)
                cost += 100 * e_mid
                cost += 6 * self.collides(q, target=target) + 4 * self.collides(q_mid, target=target)
            if best is None or cost < best[0]:
                best = (cost, np.radians(deg))
        return best[1]
