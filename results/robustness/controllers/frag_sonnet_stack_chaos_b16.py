"""Pick-and-stack controller for the G1 right arm + Dex3 hand.

Phases: (1) identify command delay and limp index finger, (2) probe the table with
the thumb tip to calibrate the shoulder-pitch sensor, (3) top-down grasp with
retries, (4) place with feedback on the measured cube pose, (5) release, retreat.
"""
import numpy as np
import mujoco

DT = 0.04
CUBE = 0.05


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def yaw_R(psi):
    """Top-down hand orientation: x (fingers) horizontal at yaw psi, y (palm) down."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, 0.0, -s], [s, 0.0, c], [0.0, -1.0, 0.0]])


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def expm(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def quat_R(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float) / np.linalg.norm(q))
    return m.reshape(3, 3)


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.qadr = np.array(robot.arm_qpos_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.home = np.array(robot.home_arm)
        self.table = robot.table_height
        self._collect_hand_vertices()
        self.bias = np.zeros(7)        # sensor reading minus true angle
        self.sag = np.zeros(7)         # target minus measured (gravity)
        self.delay = 0
        self.limp = False
        self.closure = 0.0
        self.cmd = self.home.copy()
        self.seeds = [np.array([0.3, -0.5, -0.2, 0.3, 0.0, 0.0, 0.0]), self.home,
                      np.array([0.2, -0.8, 0.2, 0.0, 0.0, 0.0, 0.0]),
                      np.array([0.5, -0.3, -0.3, -0.3, 0.0, 0.0, 0.0])]
        self.rest = self.seeds[0].copy()
        self.ik_hi = self.hi - 0.01
        self.ik_hi[1] = -0.1          # keeps the upper arm out of the torso
        self.q_ik = self.home.copy()
        self.p_ref = None
        self.R_ref = None
        self.o = None
        self.gen = None
        self.n = 0

    # ------------------------------------------------------------ kinematics
    def _collect_hand_vertices(self):
        m = self.m
        self.verts = []
        for i in range(m.ngeom):
            b = m.body(int(m.geom_bodyid[i])).name
            if not (b.startswith("right_hand") or b.startswith("right_wrist")):
                continue
            if m.geom_contype[i] == 0 and m.geom_conaffinity[i] == 0:
                continue
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[i]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                self.verts.append((i, np.array(m.mesh_vert[a:a + n])))
            elif m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
                s = m.geom_size[i]
                v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
                self.verts.append((i, v))

    def _set(self, q, hand=None):
        self.d.qpos[self.qadr] = q
        if hand is not None:
            self.d.qpos[self.hadr] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q):
        self._set(q)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def lowest(self, q, hand):
        self._set(q, hand)
        z = 10.0
        for gid, v in self.verts:
            R = self.d.geom_xmat[gid].reshape(3, 3)
            z = min(z, float(np.min(v @ R[2]) + self.d.geom_xpos[gid][2]))
        return z

    def torso_hit(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_fwdPosition(self.m, self.d)
        torso = self.m.body("torso_link").id
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b = (self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2])
            if torso in b and c.dist < -0.002:
                return True
        return False

    def reach(self, points, R):
        """Best IK branch for reaching all the points with orientation R."""
        best = None
        for seed in [self.q_ik.copy(), self.rest] + self.seeds:
            q = seed
            worst = 0.0
            first = None
            for p in points:
                q = self.ik(p, R, q, 50, seed)
                cp, cR = self.fk(q)
                err = np.linalg.norm(cp - p) + 0.05 * np.linalg.norm(rotvec(R @ cR.T))
                if self.torso_hit(q):
                    err += 0.05
                worst = max(worst, err)
                first = q if first is None else first
            if best is None or worst < best[0]:
                best = (worst, first)
            if worst < 0.002:
                break
        return best

    def ik(self, p, R, q0, iters=8, rest=None):
        q = q0.copy()
        rest = self.rest if rest is None else rest
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            cp, cR = self.fk(q)
            ep = p - cp
            er = 0.5 * sum(np.cross(cR[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 3e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dadr], 0.3 * jr[:, self.dadr]])
            e = np.concatenate([ep, 0.3 * er])
            free = np.ones(7)
            for _pass in range(3):
                Jf = J * free
                Jp = Jf.T @ np.linalg.inv(Jf @ Jf.T + 1e-4 * np.eye(6))
                dq = Jp @ e + (np.eye(7) - Jp @ Jf) @ (0.03 * (rest - q) * free)
                # joints pushing against a limit drop out and the others take over
                stuck = ((q + dq > self.ik_hi + 1e-6) & (q >= self.ik_hi - 0.02)) | \
                        ((q + dq < self.lo + 0.01 - 1e-6) & (q <= self.lo + 0.03))
                if not np.any(stuck & (free > 0)):
                    break
                free[stuck] = 0.0
            nd = np.max(np.abs(dq))
            if nd > 0.25:
                dq *= 0.25 / nd
            q = np.clip(q + dq, self.lo + 0.01, self.ik_hi)
        return q

    # ------------------------------------------------------------ observation
    def q_true(self):
        return np.asarray(self.o["qpos"][:7], float) - self.bias

    def hand_q(self):
        return np.asarray(self.o["qpos"][7:14], float)

    def block(self, name):
        return np.array(self.o["blocks"][name]["pos"], float)

    def block_R(self, name):
        return quat_R(self.o["blocks"][name]["quat"])

    # ------------------------------------------------------------ actions
    def act(self, obs):
        self.o = obs
        v = np.abs(np.asarray(obs["qvel"][:7], float))
        err = np.asarray(obs["arm_target"], float) - np.asarray(obs["qpos"][:7], float)
        if self.n > 15 and np.max(v) < 0.12:
            self.sag += 0.15 * (np.clip(err, -0.06, 0.06) - self.sag)
        if self.gen is None:
            self.gen = self.script()
        self.n += 1
        try:
            return next(self.gen)
        except StopIteration:
            return np.r_[self.cmd, self.closure]
        except Exception as e:          # never crash the episode: start over
            print("recovering from", repr(e))
            self.gen = None
            return np.r_[self.cmd, self.closure]

    def step(self, solve=True):
        """Command the arm to the current reference pose."""
        if solve:
            self.q_ik = self.ik(self.p_ref, self.R_ref, self.q_ik)
        want = self.q_ik + self.bias + self.sag
        self.cmd = self.cmd + np.clip(want - self.cmd, -0.078, 0.078)
        self.cmd = np.clip(self.cmd, self.lo, self.hi)
        return np.r_[self.cmd, self.closure]

    def move(self, p, R=None, speed=0.25, wspeed=1.6, closure=None):
        p0, R0 = self.p_ref.copy(), self.R_ref.copy()
        R = R0 if R is None else R
        w = rotvec(R @ R0.T)
        T = max(np.linalg.norm(p - p0) / speed, np.linalg.norm(w) / wspeed, DT)
        n = int(np.ceil(T / DT))
        c0 = self.closure
        for k in range(1, n + 1):
            s = k / n
            s = 0.5 * s + 0.5 * (s * s * (3 - 2 * s))
            self.p_ref = p0 + s * (p - p0)
            self.R_ref = expm(s * w) @ R0
            if closure is not None:
                self.closure = c0 + (closure - c0) * k / n
            yield self.step()

    def wait(self, n):
        for _ in range(n):
            yield self.step()

    def settle(self, extra=5):
        yield from self.wait(self.delay + extra)

    # ------------------------------------------------------------ planning helpers
    def others(self, name):
        return [self.block(c) for c in ("red", "green", "blue") if c != name]

    def obstructed(self, name, psi):
        """How much other cubes / bin walls are in the way (fingers, thumb), 0..1."""
        pos = self.block(name)
        x = np.array([np.cos(psi), np.sin(psi)])
        z = np.array([-np.sin(psi), np.cos(psi)])
        ring = np.array([[i, j] for i in (-1, -0.5, 0, 0.5, 1) for j in (-1, -0.5, 0, 0.5, 1)
                         if max(abs(i), abs(j)) == 1], float)
        pts = [o[:2] + 0.026 * ring for o in self.others(name) if o[2] < self.table + 0.1]
        pts += [np.array(self.r.bin_xy[k]) + 0.062 * ring for k in self.r.bin_xy]
        rel = np.vstack(pts) - pos[:2]
        a, b = rel @ x, rel @ z
        sides = []                      # index finger (+z side), middle finger (-z)
        for side in (b, -b):
            hit = (a > 0.025) & (a < 0.1) & (side > 0.008) & (side < 0.05)
            sides.append(0.2 + 0.8 * min(1.0, (0.1 - a[hit].min()) / 0.04) if np.any(hit) else 0.0)
        thumb = 0.0
        hit = (a > -0.075) & (a < -0.025) & (np.abs(b) < 0.025)
        if np.any(hit):
            thumb = 0.2 + 0.8 * min(1.0, (0.075 + a[hit].max()) / 0.04)
        return sides[0], sides[1], thumb

    def choose_grasp(self, name):
        """Hand orientation (and IK posture) for picking up a cube."""
        pos = self.block(name)
        R = self.block_R(name)
        i = int(np.argmin(np.abs(R[2])))        # a horizontal face normal
        base = np.arctan2(R[1, i], R[0, i])
        cands = []
        for k in range(4):
            psi = (base + k * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
            index, middle, thumb = self.obstructed(name, psi)
            if self.limp:       # the middle finger is the only one that can grip
                fingers = 6.0 * middle
            else:               # one free finger is enough, two are better
                fingers = 1.5 * (index + middle) + 4.0 * min(index, middle)
            cost = abs(psi - np.radians(25)) + fingers + 5.0 * thumb
            cands.append((cost, psi))
        cands.sort()
        best = None
        p = pos + np.array([0, 0, 0.005])
        for tilt in (0.0, -0.3, 0.3):
            for cost, psi in cands:
                cost += abs(tilt)
                if best is not None and cost >= best[0]:
                    continue
                Rg = yaw_R(psi) @ expm(np.array([tilt, 0.0, 0.0]))
                err, q = self.reach([p + [0, 0, 0.1], p], Rg)
                cost += 300 * max(0.0, err - 0.002)
                if best is None or cost < best[0]:
                    best = (cost, Rg, q)
        return best[1], best[2]

    def plan_transport(self, name, goal):
        """Arm configuration that brings the held cube to `goal` (yaw is free)."""
        p0, R0h = self.fk(self.q_true())
        rel = R0h.T @ (self.block(name) - p0)
        R0 = self.level_R(name)
        q0 = self.q_ik.copy()
        best = None
        for dpsi in np.radians([0, 25, -25, 50, -50, 80, -80, 120, -120]):
            c = abs(dpsi) * 0.3
            if best is not None and c >= best[0]:
                continue
            Rg = expm(np.array([0.0, 0.0, dpsi])) @ R0
            p = goal - Rg @ rel
            err, q = self.reach([p, p - [0, 0, 0.045]], Rg)
            c += 300 * max(0.0, err - 0.002)
            # check the joint-space path: hand tilt, cube height, torso
            tilt, dip = 0.0, 0.0
            for s in (0.2, 0.35, 0.5, 0.65, 0.8):
                qs = q0 + s * (q - q0)
                ps, Rs = self.fk(qs)
                tilt = max(tilt, np.arccos(np.clip(-Rs[2, 1], -1, 1)))
                dip = max(dip, self.table + 0.11 - (ps + Rs @ rel)[2])
                if self.torso_hit(qs):
                    c += 1.0
            c += 6.0 * max(0.0, tilt - 0.25) + 60.0 * max(0.0, dip)
            # a straight Cartesian path keeps the cube level, if the arm can follow it
            w = rotvec(Rg @ self.R_ref.T)
            qs, worst = q0, 0.0
            for s in np.linspace(0.1, 1.0, 10):
                ps = self.p_ref + s * (p - self.p_ref)
                Rs = expm(s * w) @ self.R_ref
                prev, qs = qs, self.ik(ps, Rs, qs, 12, q)
                if np.max(np.abs(qs - prev)) > 0.1 + 0.12 * (np.linalg.norm(w) + 4 * np.linalg.norm(p - self.p_ref)):
                    worst = 1.0       # the arm would have to jump to another posture
                cp, cR = self.fk(qs)
                worst = max(worst, worst if worst == 1.0 else 0.0,
                            np.linalg.norm(cp - ps) + 0.1 * np.linalg.norm(rotvec(Rs @ cR.T)))
                if self.torso_hit(qs):
                    worst = 1.0
            straight = worst < 0.012
            if straight:
                c = abs(dpsi) * 0.3 + 300 * max(0.0, err - 0.002)
            else:
                c += 0.5
            if best is None or c < best[0]:
                best = (c, q, p, Rg, straight)
        return best[1:]

    def move_joints(self, q_goal, speed=0.9):
        q0 = self.q_ik.copy()
        n = max(5, int(np.max(np.abs(q_goal - q0)) / speed / DT))
        for k in range(1, n + 1):
            s = k / n
            s = 0.3 * s + 0.7 * (s * s * (3 - 2 * s))
            self.q_ik = q0 + s * (q_goal - q0)
            self.p_ref, self.R_ref = self.fk(self.q_ik)
            yield self.step(solve=False)

    def probe_spot(self, avoid=None):
        cubes = [self.block(c)[:2] for c in ("red", "green", "blue")]
        bins = [np.array(self.r.bin_xy[k]) for k in self.r.bin_xy]
        tgt = self.block(self.task["target"])[:2]
        best = None
        # x >= 0.25: the table edge is at 0.14 and the hand may be 4 cm off
        for x in np.arange(0.25, 0.35, 0.01):
            for y in np.arange(-0.34, -0.08, 0.02):
                s = np.array([x, y])
                if avoid is not None and np.linalg.norm(s - avoid) < 0.05:
                    continue
                # where the thumb tip may really be: the sensor may be off
                margin = 1.0
                for dx in (-0.035, 0.0, 0.035):
                    t = s - np.array([0.042 - dx, 0.02])
                    for c in cubes:
                        margin = min(margin, np.linalg.norm(t - c) - 0.065)
                    for c in bins:
                        margin = min(margin, np.linalg.norm(np.maximum(np.abs(t - c) - 0.065, 0)) - 0.03)
                cost = 0.3 * np.linalg.norm(s - tgt) - 4.0 * min(margin, 0.02)
                if best is None or cost < best[0]:
                    best = (cost, s)
        return best[1]

    # ------------------------------------------------------------ the task
    def script(self):
        r = self.r
        self.q_ik = self.q_true()
        self.cmd = self.q_ik.copy()
        self.p_ref, self.R_ref = self.fk(self.q_ik)
        target, dest = self.task["target"], self.task["destination"]

        spot = self.probe_spot()
        hover = np.array([spot[0], spot[1], self.table + 0.11])
        best = None
        for psi in np.radians([25, 50, 0]):
            err, q = self.reach([hover, hover - [0, 0, 0.1]], yaw_R(psi))
            if best is None or err < best[0]:
                best = (err, psi, q)
            if err < 0.002:
                break
        _, psi, q_hover = best
        self.rest = q_hover
        q_start = self.q_ik.copy()

        # --- delay and finger identification while moving to the probe spot
        self.closure = 0.4
        n_move = max(20, int(np.max(np.abs(q_hover - q_start)) / 1.2 / DT))
        delay = None
        checked = False
        k = 0
        while k < n_move or not checked:
            # obs at step k reflects the action sent at step k-1-delay
            if delay is None and k > 0 and self.o["closure"] > 0.05:
                delay = k - 1
                self.delay = delay
            if not checked and ((delay is not None and k >= 2 * delay + 1 + 9) or k > 60):
                h = self.hand_q()
                mid, idx = h[5] + h[6], h[3] + h[4]
                tgt_sum = 0.4 / 0.5 * 1.9
                self.limp = bool(mid > 0.6 * tgt_sum and abs(idx - tgt_sum) > 0.35 * tgt_sum)
                checked = True
                self.closure = 0.0
                print("delay", delay, "limp", self.limp, "hand", np.round(h, 2))
            k += 1
            s = min(1.0, k / n_move)
            s = s * s * (3 - 2 * s)
            self.q_ik = q_start + s * (q_hover - q_start)     # joint-space move
            self.p_ref, self.R_ref = self.fk(self.q_ik)
            yield self.step(solve=False)

        # --- probe the table
        yield from self.settle(8)
        if not (yield from self.probe(spot)):
            spot = self.probe_spot(avoid=spot)
            p = np.array([spot[0], spot[1], self.p_ref[2]])
            yield from self.move(p, speed=0.2)
            yield from self.settle(6)
            yield from self.probe(spot)

        # --- grasp
        offsets = [(0.0, 0.0), (0.012, 0.0), (-0.012, 0.0), (0.0, 0.015), (0.0, -0.015), (0.0, 0.0)]
        attempt = 0
        while True:
            off = offsets[attempt % len(offsets)]
            ok = yield from self.grasp(target, off, attempt)
            if ok:
                ok = yield from self.place(target, dest)
                if ok:
                    break
            attempt += 1
        while True:
            yield self.step()

    def probe(self, spot):
        start = self.p_ref.copy()
        hq0 = []
        base = []
        for _ in range(4):
            a = self.q_true()
            t = np.asarray(self.o["arm_target"], float) - self.bias
            base.append(self.fk(a)[0] - self.fk(t)[0])
            hq0.append(self.hand_q())
            yield self.step()
        base = np.mean(base, axis=0)
        hq0 = np.mean(hq0, axis=0)
        speed = 0.05 if self.delay < 4 else 0.035
        zmin = self.table - 0.045
        hit = None
        count = 0
        k = 0
        moving = []        # tracking error while descending freely (servo lag)
        while True:
            a = self.q_true()
            t = np.asarray(self.o["arm_target"], float) - self.bias
            dev = self.fk(a)[0] - self.fk(t)[0] - base
            dh = np.max(np.abs(self.hand_q() - hq0)[:3])
            k += 1
            if self.delay + 7 <= k < self.delay + 12:
                moving.append(dev)
            elif k >= self.delay + 12:
                dev = dev - np.mean(moving, axis=0)
            if dh > 0.012 or (k >= self.delay + 12 and dev[2] > 0.0025):
                count += 1
            else:
                count = 0
            if count >= 2:
                hit = (a.copy(), self.hand_q())
                break
            if self.p_ref[2] <= zmin:
                for _ in range(self.delay + 6):
                    yield self.step()
                break
            self.p_ref = self.p_ref - [0, 0, speed * DT]
            yield self.step()
        if hit is not None:
            qm = hit[0] + self.bias          # raw reading
            lo, hi = -0.3, 0.3
            f = lambda b: self.lowest(qm - np.r_[b, np.zeros(6)], hit[1]) - self.table
            flo, fhi = f(lo), f(hi)
            if flo * fhi < 0:
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    fm = f(mid)
                    if fm * flo > 0:
                        lo, flo = mid, fm
                    else:
                        hi = mid
                b = 0.5 * (lo + hi)
            else:
                b = 0.0
            print("probe hit at ref z %.4f, bias estimate %.4f rad" % (self.p_ref[2], b))
            # a huge value means the thumb landed on something above the table
            valid = 0.0 < abs(b) < 0.19 or (b == 0.0 and flo * fhi < 0)
            if abs(b) > 0.035 and valid:
                self.bias[0] = b
        else:
            print("probe: no contact")
            valid = False
        # lift again, restarting the reference from where the arm really is
        self.q_ik = self.q_true()
        p, _ = self.fk(self.q_ik)
        self.p_ref = p
        yield from self.move(np.array([p[0], p[1], start[2] + 0.02]), speed=0.15)
        return valid

    def grasp(self, name, off, attempt):
        R, self.rest = self.choose_grasp(name)
        x, z = R[:, 0], R[:, 2]
        zoff = 0.014 if self.limp else 0.0

        # a cube beyond the fingers: grasp higher so they pass over it
        index, middle, _ = self.obstructed(name, np.arctan2(x[1], x[0]))
        lift = 0.008 if min(index, middle) > 0 else 0.0
        if not self.limp and max(index, middle) > 0.3 and min(index, middle) < 0.1:
            # one finger is blocked: line the cube up with the thumb and the other
            zoff = 0.012 if index > middle else -0.012

        def goal():
            c = self.block(name)
            p = c + off[0] * x + off[1] * z + zoff * z
            p[2] = max(c[2] + 0.005, self.table + 0.030) + lift
            return p

        g = goal()
        above = g + [0, 0, 0.10]
        travel_z = max(above[2], self.p_ref[2])
        yield from self.move(np.array([self.p_ref[0], self.p_ref[1], travel_z]), speed=0.2, closure=0.0)
        yield from self.move_joints(self.rest, speed=1.1)     # posture above the cube
        yield from self.move(above, R, speed=0.2)
        yield from self.settle(5)
        g = goal()
        yield from self.correct(g + [0, 0, 0.07], R)
        yield from self.move(g + [0, 0, 0.03], R, speed=0.15)
        yield from self.move(g, R, speed=0.08)
        yield from self.settle(4)
        yield from self.correct(goal(), R)
        p, cR = self.fk(self.q_true())
        print("pre-close hand error", np.round(cR.T @ (p - goal()), 3), "rot", np.round(rotvec(cR.T @ R), 2),
              "cube", np.round(cR.T @ (self.block(name) - p), 3))
        z0 = self.block(name)[2]
        # close
        n = 22
        c0 = self.closure
        for k in range(1, n + 1):
            self.closure = c0 + (1.0 - c0) * k / n
            yield self.step()
        yield from self.settle(6)
        print("closed hand", np.round(self.hand_q(), 2))
        yield from self.move(self.p_ref + [0, 0, 0.06], speed=0.10)
        yield from self.settle(5)
        c = self.block(name)
        p, _ = self.fk(self.q_true())
        ok = c[2] > z0 + 0.03 and np.linalg.norm(c - p) < 0.09
        if ok and np.max(np.abs(self.block_R(name)[2])) < np.cos(0.4):
            # held crooked (a finger on the top face): put it back and try again
            print("crooked grasp")
            yield from self.move(self.p_ref - [0, 0, 0.055], speed=0.08)
            yield from self.settle(3)
            yield from self.move(self.p_ref, speed=0.1, closure=0.0)
            yield from self.settle(8)
            yield from self.move(self.p_ref + [0, 0, 0.09], speed=0.1)
            return False
        print("grasp attempt", attempt, "ok", ok, "rel", np.round(self.fk(self.q_true())[1].T @ (c - p), 3))
        return ok

    def correct(self, goal, R):
        """Remove the remaining difference between measured and wanted hand pose."""
        p, cR = self.fk(self.q_true())
        e = goal - p
        if np.linalg.norm(e) > 0.003 and np.linalg.norm(e) < 0.04:
            keep = self.p_ref.copy()
            yield from self.move(keep + e, R, speed=0.05)
            yield from self.settle(3)

    def holding(self, name):
        p, _ = self.fk(self.q_true())
        return np.linalg.norm(self.block(name) - p) < 0.09

    def level_R(self, name):
        """Hand orientation that would make the held cube sit flat."""
        _, Rh = self.fk(self.q_true())
        Rc = self.block_R(name)
        i = int(np.argmax(np.abs(Rc[2])))
        up = Rc[:, i] * np.sign(Rc[2, i])
        axis = np.cross(up, [0, 0, 1.0])
        s = np.linalg.norm(axis)
        ang = np.arctan2(s, up[2])
        if s < 1e-6 or ang > 0.4:
            return self.R_ref
        return expm(axis / s * ang) @ self.R_ref

    def place(self, name, dest):
        def aim(h):
            d = self.block(dest)
            return d + [0, 0, CUBE + h]

        # lift high enough to clear the third cube and bin walls
        c = self.block(name)
        hz = max(aim(0.045)[2], self.table + 0.125)
        if c[2] < hz:
            yield from self.move(self.p_ref + [0, 0, hz - c[2]], speed=0.15)
            yield from self.settle(3)
        if not self.holding(name):
            return False
        goal = aim(0.045)
        goal[2] = max(goal[2], hz)
        self.rest, p, R, straight = self.plan_transport(name, goal)
        if straight:
            yield from self.move(p, R, speed=0.2, wspeed=1.0)
        else:
            yield from self.move_joints(self.rest, speed=0.7)
        yield from self.settle(4)
        # closed-loop alignment on the measured cube pose
        for h in (0.04, 0.015, 0.002):
            if not self.holding(name):
                return False
            R = self.level_R(name)
            c = self.block(name)
            p = self.fk(self.q_true())[0]
            # account for how the rotation correction swings the cube
            swing = (R @ self.R_ref.T - np.eye(3)) @ (c - p)
            e = aim(h) - (c + swing)
            yield from self.move(self.p_ref + e, R, speed=0.06 if h < 0.03 else 0.12)
            yield from self.settle(5)
        for _ in range(3):
            e = aim(0.001) - self.block(name)
            if np.linalg.norm(e[:2]) < 0.006 and abs(e[2]) < 0.004:
                break
            yield from self.move(self.p_ref + e, speed=0.04)
            yield from self.settle(5)
        if not self.holding(name):
            return False
        c = self.block(name)
        d = self.block(dest)
        print("release error", np.round(c - d - [0, 0, CUBE], 4))
        # release: first drop the squeeze to where the fingers really are, so
        # that they let go without dragging the cube, then open while lifting
        h = self.hand_q()
        fingers = [5] if self.limp else [3, 5]
        frac = min(min(h[i] / 1.5, h[i + 1] / 0.4) for i in fingers)
        c_end = float(np.clip(0.5 * frac - 0.05, 0.0, 0.47))
        c0 = self.closure
        for k in range(1, 13):
            self.closure = c0 + (c_end - c0) * k / 12
            yield self.step()
        yield from self.settle(6)
        # ease the fingers off the cube's face while starting to lift
        away = self.R_ref[:, 0] * np.array([1.0, 1.0, 0.0])
        yield from self.move(self.p_ref + 0.008 * away + [0, 0, 0.012], speed=0.03)
        yield from self.move(self.p_ref + [0, 0, 0.08], speed=0.08, closure=0.0)
        yield from self.settle(20)
        c = self.block(name)
        d = self.block(dest)
        if np.linalg.norm(c[:2] - d[:2]) < 0.02 and abs(c[2] - d[2] - CUBE) < 0.01:
            yield from self.wait(25)
            return True
        print("placement failed", np.round(c - d, 3))
        return False
