import numpy as np
import mujoco

DT = 0.04
PRESHAPE = 0.36


def rot_log(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def rot_exp(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def down_frame(psi):
    """Palm-down hand: x (fingers) horizontal at yaw psi, y (out of palm) down."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.c_[x, y, np.cross(x, y)]


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        m = robot.model
        self.m = m
        self.d = mujoco.MjData(m)
        self.sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, robot.grasp_site)
        self.hand_adr = np.array(robot.hand_qpos_adr)
        self.arm_adr = np.array(robot.arm_qpos_adr)
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.home = np.array(robot.home_arm)
        self.table = robot.table_height
        self.h = robot.block_half_size
        # hand collision vertices for the lowest point computation
        self.verts = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if not (name.startswith("right_hand") or name.startswith("right_wrist")):
                continue
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                V = np.array(m.mesh_vert[a:a + n], dtype=float)
            else:
                s = m.geom_size[g]
                V = np.array([[i * s[0], j * s[1], k * s[2]] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
            self.verts.append((g, V))
        # private free-motion predictor (no contacts) used to feel the table
        self.pd = mujoco.MjData(m)
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        acts = {int(m.actuator_trnid[i, 0]): i for i in range(m.nu)}
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.arm_act = [acts[jid(n)] for n in robot.arm_joints]
        self.hand_act = [acts[jid(n)] for n in robot.hand_joints]

        self.delta = np.zeros(7)          # sensed = true + delta
        self.sent = None                  # last sent target (sensor coords)
        self.closure = 0.0
        self.obs = None
        self.delay = None
        self.limp_index = False
        self.limp_middle = False
        self.limp_off, self.limp_h, self.limp_yaw = 0.014, 0.0, 0.52
        self.grasp_h = 0.01
        self.failed = []                  # (cube position, hand yaw) of failed grasps
        self.gen = self.run()

    # ------------------------------------------------------------ kinematics
    def fk(self, q, hand=None):
        d = self.d
        d.qpos[:] = self.obs["kin"].qpos
        d.qpos[self.arm_adr] = q
        if hand is not None:
            d.qpos[self.hand_adr] = hand
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def jac(self):
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
        a = self.r.arm_dof_adr
        return jp[:, a], jr[:, a]

    def ik(self, p, R, q0, iters=40):
        q = q0.copy()
        for _ in range(iters):
            cp, cR = self.fk(q)
            ep = p - cp
            er = 0.5 * sum(np.cross(cR[:, k], R[:, k]) for k in range(3))
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
                break
            jp, jr = self.jac()
            J = np.vstack([jp, 0.3 * jr])
            e = np.r_[ep, 0.3 * er]
            free = np.ones(7)
            for _k in range(3):     # drop joints that are pushed against a limit
                Jf = J * free
                Ji = Jf.T @ np.linalg.solve(Jf @ Jf.T + 1e-4 * np.eye(6), np.eye(6))
                dq = Ji @ e + (np.eye(7) - Ji @ Jf) @ (0.03 * (self.home - q) * free)
                stuck = ((q <= self.lo + 1e-6) & (dq < 0)) | ((q >= self.hi - 1e-6) & (dq > 0))
                if not np.any(stuck & (free > 0)):
                    break
                free[stuck] = 0
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return q

    def ik_error(self, p, R):
        q = self.ik(p, R, self.home, iters=80)
        cp, cR = self.fk(q)
        return np.linalg.norm(p - cp) + 0.1 * np.linalg.norm(rot_log(R @ cR.T)), q

    def limit_cost(self, q):
        """Penalty for configurations close to joint limits (wrist links jam there)."""
        room = np.minimum(q - self.lo, self.hi - q)
        return float(np.clip(0.3 - room, 0, None).sum())

    def bin_cost(self, gp, R):
        """Penalty when the open fingers would come down on a bin wall."""
        half = self.r.bin_inner_half_size + self.r.bin_wall_thickness + 0.015
        cost = 0.0
        for dx in (0.07, 0.10):
            for dz in (-0.03, 0.03):
                p = gp + dx * R[:, 0] + dz * R[:, 2]
                for b in self.r.bin_xy.values():
                    if abs(p[0] - b[0]) < half and abs(p[1] - b[1]) < half:
                        cost += 0.8
        return cost

    def lowest(self, q, hand):
        self.fk(q, hand)
        z = 10.0
        for g, V in self.verts:
            R = self.d.geom_xmat[g].reshape(3, 3)
            z = min(z, float((V @ R[2]).min() + self.d.geom_xpos[g][2]))
        return z

    # ------------------------------------------------------------ state
    @property
    def q_true(self):
        return self.obs["qpos"][:7] - self.delta

    @property
    def cmd_true(self):
        return self.sent - self.delta

    def site_now(self):
        return self.fk(self.q_true, self.obs["qpos"][7:])

    def block(self, c):
        return np.array(self.obs["blocks"][c]["pos"])

    def block_R(self, c):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.array(self.obs["blocks"][c]["quat"], dtype=float))
        return R.reshape(3, 3)

    # ------------------------------------------------------------ actions
    def step(self, q_cmd=None, closure=None):
        """Command a true joint target; returns the action (to be yielded)."""
        if q_cmd is not None:
            want = np.clip(q_cmd + self.delta, self.lo, self.hi)
            self.sent = self.sent + np.clip(want - self.sent, -0.078, 0.078)
        if closure is not None:
            self.closure = float(np.clip(closure, 0, 1))
        return np.r_[self.sent, self.closure]

    def wait(self, n, closure=None):
        for _ in range(n):
            yield self.step(closure=closure)

    def settle(self, extra=4):
        yield from self.wait((self.delay or 0) + extra)

    def move(self, p, R, speed=0.25, wspeed=2.0, closure=None):
        """Straight-line cartesian move of the commanded grasp site."""
        p0, R0 = self.fk(self.cmd_true)
        w = rot_log(R @ R0.T)
        T = max(np.linalg.norm(p - p0) / speed, np.linalg.norm(w) / wspeed, 3 * DT)
        n = int(np.ceil(1.25 * T / DT))
        c0 = self.closure
        q = self.cmd_true.copy()
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s) * 0.6 + s * 0.4
            q = self.ik(p0 + s * (p - p0), rot_exp(s * w) @ R0, q, iters=15)
            cl = None if closure is None else c0 + (closure - c0) * min(1, 2 * s)
            yield self.step(q, cl)
        q = self.ik(p, R, q)
        for _ in range(40):
            if np.abs(np.clip(q + self.delta, self.lo, self.hi) - self.sent).max() < 1e-4:
                break
            yield self.step(q)

    def travel(self, p, R, closure=None):
        """Long move: straight line if the arm can follow it, else through joint space."""
        goal = self.ik(p, R, self.home, iters=80)
        cp, cR = self.fk(goal)
        if np.linalg.norm(cp - p) > 0.004:      # try again from the current configuration
            g2 = self.ik(p, R, self.cmd_true, iters=80)
            cp2, _ = self.fk(g2)
            if np.linalg.norm(cp2 - p) < np.linalg.norm(cp - p):
                goal = g2
        q0 = self.cmd_true.copy()
        p0, R0 = self.fk(q0)
        w = rot_log(R @ R0.T)
        n = max(5, int(np.ceil(1.3 * np.abs(goal - q0).max() / 0.06)),
                int(np.ceil(np.linalg.norm(p - p0) / (0.25 * DT))))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s) * 0.6 + s * 0.4
            # keep the hand on the straight line (no dipping into cubes) where the arm can
            seed = q0 + s * (goal - q0)
            pi, Ri = p0 + s * (p - p0), rot_exp(s * w) @ R0
            q = self.ik(pi, Ri, seed, iters=12)
            cp, _ = self.fk(q)
            if np.linalg.norm(cp - pi) > 0.02:
                q = seed
            yield self.step(q, closure)
        for _ in range(40):
            if np.abs(np.clip(goal + self.delta, self.lo, self.hi) - self.sent).max() < 1e-4:
                break
            yield self.step(goal)

    # ------------------------------------------------------------ start checks + calibration
    def watch_start(self, hand0):
        """Called every step at the start: measure command delay and dead fingers."""
        k = self.k_start
        self.k_start += 1
        if self.delay is None and self.obs["closure"] > 0.1:
            self.delay = max(0, k - 1)
            self.delay_seen = k
        if self.delay is not None and k >= self.delay_seen + 6 and not self.checked:
            hq = self.obs["qpos"][7:]
            idx = abs(hq[3] - hand0[3])
            mid = abs(hq[5] - hand0[5])
            self.limp_index = idx < 0.3 and mid > 0.3
            self.limp_middle = mid < 0.3 and idx > 0.3
            self.checked = True
            print("delay", self.delay, "limp_index", self.limp_index, "limp_middle", self.limp_middle)

    def move_to_probe(self, R, start):
        """Head for the probe pose while wiggling the fingers."""
        hand0 = self.obs["qpos"][7:].copy()
        self.k_start, self.checked = 0, False
        p0, R0 = self.fk(self.cmd_true)
        w = rot_log(R @ R0.T)
        n = int(np.ceil(max(np.linalg.norm(start - p0) / 0.25, np.linalg.norm(w) / 1.6) / DT))
        q = self.cmd_true.copy()
        for i in range(1, 80):
            s = min(1.0, i / n)
            s = s * s * (3 - 2 * s) * 0.6 + s * 0.4
            q = self.ik(p0 + s * (start - p0), rot_exp(s * w) @ R0, q, iters=15)
            yield self.step(q, 0.0 if self.checked else 0.25)
            self.watch_start(hand0)
            if i >= n and self.checked:
                break
        if self.delay is None:
            self.delay = 0

    def calibrate(self):
        """Touch the table with the open hand to find a shoulder-pitch sensor offset."""
        px, py = 0.27, -0.40
        R = down_frame(np.radians(-20))
        start = np.array([px, py, 0.875])
        yield from self.move_to_probe(R, start)
        yield from self.move(start, R, speed=0.2, closure=0.0)
        yield from self.settle(3)
        q = self.cmd_true.copy()
        z = start[2]
        pd = self.pd
        pd.qpos[:] = self.obs["kin"].qpos
        pd.qvel[:] = 0
        pd.qvel[self.r.arm_dof_adr] = self.obs["qvel"][:7]
        hist = []
        contact = None
        speed = 0.07
        for i in range(self.delay + 75):
            z = max(start[2] - 0.145, z - speed * DT)
            q = self.ik(np.array([px, py, z]), R, q, iters=10)
            yield self.step(q)
            # free-motion prediction of the arm for the commands actually executed
            pd.ctrl[self.arm_act] = self.obs["arm_target"]
            pd.ctrl[self.hand_act] = self.obs["qpos"][7:]
            for _ in range(int(round(DT / self.m.opt.timestep))):
                mujoco.mj_step(self.m, pd)
            res = self.obs["qpos"][:7] - pd.qpos[self.arm_adr]
            self.fk(self.q_true)
            jp, _ = self.jac()
            hist.append(float(jp[2] @ res))
            if len(hist) > 7:
                rise = np.mean(hist[-2:]) - np.mean(hist[-7:-4])
                if rise > 0.0035:
                    contact = self.obs["qpos"].copy()
                    break
        if contact is None:
            print("calibration: no contact")
        else:
            qm, hand = contact[:7], contact[7:]
            e0 = np.eye(7)[0]
            a, b = -0.3, 0.3
            fa = self.lowest(qm - a * e0, hand) - self.table
            for _ in range(30):
                c = 0.5 * (a + b)
                fc = self.lowest(qm - c * e0, hand) - self.table
                if (fc > 0) == (fa > 0):
                    a, fa = c, fc
                else:
                    b = c
            dlt = 0.5 * (a + b)
            print("calibration: shoulder offset deg", round(np.degrees(dlt), 2), "t", round(self.obs["t"], 2))
            if 2.5 < abs(np.degrees(dlt)) < 14:
                if abs(abs(np.degrees(dlt)) - 8) < 2.0:
                    dlt = np.sign(dlt) * np.radians(8)
                self.delta[0] = dlt
        # lift straight up from where the hand is
        p, _ = self.fk(self.q_true)
        yield from self.move(np.array([p[0], p[1], 0.92]), R, speed=0.3)

    # ------------------------------------------------------------ pick
    def choose_grasp(self, color):
        pos = self.block(color)
        yaw = self.obs["blocks"][color]["yaw"]
        others = [self.block(c) for c in self.obs["blocks"] if c != color]
        best = None
        for k in range(-2, 3):
            dead = self.limp_yaw if self.limp_index else (-self.limp_yaw if self.limp_middle else 0.0)
            psi = (yaw + dead + k * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
            if abs(psi) > np.radians(80):
                continue
            R = down_frame(psi)
            gp = self.grasp_point(pos, R)
            e1, q1 = self.ik_error(gp, R)
            e2, q2 = self.ik_error(gp + [0, 0, 0.1], R)
            cost = 100 * (e1 + e2) + 0.3 * abs(psi - 0.25)
            cost += 4.0 * (self.limit_cost(q1) + self.limit_cost(q2)) + self.bin_cost(gp, R)
            for fpos, fpsi in self.failed:
                if np.linalg.norm(fpos - pos) < 0.015 and abs(fpsi - psi) < 0.4:
                    cost += 1.5
            for o in others:
                rel = R.T @ (o - gp)  # x fingers, y down, z
                if abs(rel[2]) < 0.06 and -0.11 < rel[0] < -0.02 and rel[1] > -0.04:
                    cost += 2.0
                if abs(rel[2]) < 0.075 and 0.02 < rel[0] < 0.1 and rel[1] > -0.04:
                    cost += 1.6
            if best is None or cost < best[0]:
                best = (cost, psi, R)
        return best[1], best[2]

    def grasp_point(self, pos, R):
        gp = pos + np.array([0.0, 0.0, self.grasp_h])
        if self.limp_index:
            gp = gp + self.limp_off * R[:, 2] + [0, 0, self.limp_h]
        elif self.limp_middle:
            gp = gp - self.limp_off * R[:, 2] + [0, 0, self.limp_h]
        return gp

    def pick(self, color):
        psi, R = self.choose_grasp(color)
        pos = self.block(color)
        gp = self.grasp_point(pos, R)
        above = gp + [0, 0, 0.09]
        p, _ = self.fk(self.cmd_true)
        if p[2] < above[2] - 0.01:
            yield from self.move(np.array([p[0], p[1], above[2]]), self.fk(self.cmd_true)[1], speed=0.3, closure=0.0)
        yield from self.travel(above, R, closure=0.0)
        yield from self.settle(2)
        gp = self.grasp_point(self.block(color), R)
        # pre-shape the fingers on the way down so they reach less far (bin walls, other cubes)
        yield from self.move(gp, R, speed=0.16, closure=PRESHAPE)
        yield from self.wait(4)
        c0 = self.closure
        for i in range(1, 13):
            yield self.step(closure=c0 + (1 - c0) * i / 12)
        yield from self.wait(5)
        p, _ = self.fk(self.cmd_true)
        yield from self.move(np.array([p[0], p[1], 0.915]), R, speed=0.2)
        yield from self.settle(4)
        site, _ = self.site_now()
        Rb = self.block_R(color)
        held = self.block(color)[2] > self.table + 0.07 and np.linalg.norm(self.block(color) - site) < 0.07
        if not held:
            self.failed.append((pos, psi))
        print("pick", color, "tilt", round(float(np.degrees(np.arccos(min(1, np.abs(Rb[2]).max())))), 1),
              "held", held, "offset", np.round(self.block(color) - site, 3), "t", round(self.obs["t"], 2))
        return held

    # ------------------------------------------------------------ place
    def cube_pred(self, color):
        """Cube position once all commands already sent have taken effect."""
        p_cmd, _ = self.fk(self.cmd_true)
        p_now, _ = self.fk(self.q_true)
        return self.block(color) + p_cmd - p_now

    def level_frame(self, color, R):
        """Hand orientation that makes the held cube level."""
        Rb = self.block_R(color)
        k = int(np.argmax(np.abs(Rb[2])))
        up = Rb[:, k] * np.sign(Rb[2, k])
        axis = np.cross(up, [0, 0, 1.0])
        s = np.linalg.norm(axis)
        if s < np.sin(np.radians(1.5)) or s > np.sin(np.radians(46)):
            return R
        return rot_exp(axis / s * np.arcsin(s)) @ R

    def lost(self, color, off):
        site, _ = self.site_now()
        return np.linalg.norm(self.block(color) - site - off) > 0.035 or self.block(color)[2] < self.table + 0.04

    def place(self, color, dest):
        _, R0 = self.fk(self.cmd_true)
        goal = self.block(dest) + [0, 0, 2 * self.h]
        site, _ = self.site_now()
        off = self.block(color) - site
        # choose a hand yaw that the arm can reach at the destination (cube yaw is free)
        psi0 = np.arctan2(R0[1, 0], R0[0, 0])
        best = None
        for psi in [psi0, -0.6, -0.3, 0.0, 0.3, 0.6]:
            Rz = rot_exp(np.array([0, 0, psi - psi0]))
            Rc, off_c = Rz @ R0, Rz @ off
            e1, q1 = self.ik_error(goal - off_c, Rc)
            e2, q2 = self.ik_error(goal - off_c + [0, 0, 0.06], Rc)
            cost = 100 * (e1 + e2) + 0.2 * abs(psi - psi0)
            cost += 5.0 * (self.limit_cost(q1) + self.limit_cost(q2)) + 0.2 * self.bin_cost(goal - off_c, Rc)
            if best is None or cost < best[0]:
                best = (cost, Rc, off_c)
        _, R, off_c = best
        # travel above the destination
        above = goal - off_c + [0, 0, 0.05]
        yield from self.travel(above, R)
        yield from self.settle(3)
        site, _ = self.site_now()
        off = self.block(color) - site
        if np.linalg.norm(off) > 0.07 or self.block(color)[2] < self.table + 0.06:
            return False
        for it in range(3):
            goal = self.block(dest) + [0, 0, 2 * self.h]
            R2 = self.level_frame(color, R)
            leveled = not np.allclose(R2, R)
            err = goal + [0, 0, 0.032] - self.block(color)
            if np.linalg.norm(err) < 0.006 and not leveled:
                break
            R = R2
            p_cmd, _ = self.fk(self.cmd_true)
            yield from self.move(p_cmd + np.clip(err, -0.08, 0.08), R, speed=0.1, wspeed=0.6)
            yield from self.settle(3)
            site, _ = self.site_now()
            if leveled:
                off_new = self.block(color) - site
                if np.linalg.norm(off_new) < 0.07:
                    off = off_new
            if self.lost(color, off):
                return False
        p_cmd, _ = self.fk(self.cmd_true)
        # lower with feedback on the (predicted) cube pose
        q = self.cmd_true.copy()
        for i in range(120):
            goal = self.block(dest) + [0, 0, 2 * self.h]
            err = goal - self.cube_pred(color)
            if self.lost(color, off):
                print("lost cube while lowering")
                return False
            if err[2] > -0.001:
                break
            vz = float(np.clip(1.5 * -err[2], 0.015, 0.07))
            p_cmd[2] -= vz * DT
            if -err[2] > 0.006:
                p_cmd[:2] += 0.08 * np.clip(err[:2], -0.02, 0.02)
            p_real, _ = self.fk(self.cmd_true)
            p_cmd = p_real + np.clip(p_cmd - p_real, -0.015, 0.015)
            q = self.ik(p_cmd, R, q, iters=10)
            yield self.step(q)
        yield from self.wait(4)
        print("lowered, err", np.round(goal - self.cube_pred(color), 4), "t", round(self.obs["t"], 2))
        # release
        c0 = self.closure
        for i in range(1, 16):
            yield self.step(closure=c0 * (1 - i / 15))
        yield from self.wait(5)
        p_cmd, _ = self.fk(self.cmd_true)
        yield from self.move(p_cmd + [0, 0, 0.09], R, speed=0.12)
        return True

    # ------------------------------------------------------------ main
    def done_ok(self, color, dest):
        a, b = self.block(color), self.block(dest)
        return np.linalg.norm(a[:2] - b[:2]) < 0.019 and abs(a[2] - b[2] - 2 * self.h) < 0.009

    def run(self):
        color, dest = self.task["target"], self.task["destination"]
        yield from self.calibrate()
        for attempt in range(4):
            if self.done_ok(color, dest):
                break
            held = yield from self.pick(color)
            if held:
                yield from self.place(color, dest)
                yield from self.settle(10)
                if self.done_ok(color, dest):
                    break
            else:
                p, R = self.fk(self.cmd_true)
                yield from self.move(np.array([p[0], p[1], 0.93]), R, closure=0.0)
        while True:
            yield self.step(closure=0.0)

    def act(self, obs):
        self.obs = obs
        if self.sent is None:
            self.sent = np.array(obs["arm_target"], dtype=float)
        try:
            return next(self.gen)
        except Exception as e:      # never crash the episode: hold the last command
            print("controller exception", repr(e))
            return np.r_[self.sent, self.closure]
