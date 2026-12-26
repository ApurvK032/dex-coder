import numpy as np
import mujoco

SHOULDER = np.array([1.0, 0, 0, 0, 0, 0, 0])
DEBUG = True


def log(*a):
    if DEBUG:
        print(*a)


def site_rot(psi):
    """Palm-down hand, fingers heading psi."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = np.array([0, 0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        m = robot.model
        self.m = m
        self.d = mujoco.MjData(m)    # kinematics scratch
        self.pm = mujoco.MjData(m)   # prediction / collision scratch
        self.act_ids = [m.actuator(n).id for n in list(robot.arm_joints) + list(robot.hand_joints)]
        self.sid = m.site(robot.grasp_site).id
        self.hand_geoms = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if name.startswith("right_hand") and m.geom_contype[g] and m.geom_dataid[g] >= 0:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                self.hand_geoms.append((g, m.mesh_vert[a:a + n].astype(float).copy()))
        self.off = 0.0          # shoulder-pitch sensor error (measured = true + off)
        self.cmd = None         # arm command in measured space
        self.closure = 0.0
        self.table = robot.table_height
        self.limp_index = False
        self.limp_middle = False
        self.obs = None
        self.gen = None

    # ------------------------------------------------------------ kinematics
    def fk(self, q, hand=None):
        d = self.d
        d.qpos[self.r.arm_qpos_adr] = q
        if hand is not None:
            d.qpos[self.r.hand_qpos_adr] = hand
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=80):
        r, m, d = self.r, self.m, self.d
        q = q0.copy()
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        # both the true and the measured (biased) angle must stay inside the limits
        lo = np.maximum(r.arm_lower + 0.03, r.arm_lower + 0.01 - self.off * SHOULDER)
        hi = np.minimum(r.arm_upper - 0.03, r.arm_upper - 0.01 - self.off * SHOULDER)
        for _ in range(iters):
            x, Rc = self.fk(q)
            ep = p - x
            er = 0.5 * sum(np.cross(Rc[:, k], R[:, k]) for k in range(3))
            if np.linalg.norm(ep) < 6e-4 and np.linalg.norm(er) < 6e-3:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.vstack([jp[:, r.arm_dof_adr], 0.3 * jr[:, r.arm_dof_adr]])
            e = np.r_[ep, 0.3 * er]
            Jp = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (0.04 * (r.home_arm - q))
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, lo, hi)
        x, Rc = self.fk(q)
        er = 0.5 * sum(np.cross(Rc[:, k], R[:, k]) for k in range(3))
        return q, np.linalg.norm(p - x) + 0.1 * np.linalg.norm(er)

    def collides(self, q, env=True, curl=None):
        """Would the arm at q touch the torso (env: or a bin or another cube)?
        curl: check with the fingers this far closed (0 to 0.5)."""
        d = self.pm
        d.qpos[:] = self.obs["kin"].qpos
        d.qpos[self.r.arm_qpos_adr] = q
        if curl is not None:
            f = 2.0 * curl
            hq = np.array([0, 0.25, 0, 1.5 * f, 0.4 * f, 1.5 * f, 0.4 * f])
            if self.limp_index:
                hq[3:5] = 0
            if self.limp_middle:
                hq[5:7] = 0
            d.qpos[self.r.hand_qpos_adr] = hq
        d.qvel[:] = 0
        mujoco.mj_forward(self.m, d)
        other = ["torso", "pelvis", "waist"]
        if env:
            other += ["bin_"] + ["block_" + n for n in self.obs["blocks"] if n != self.task["target"]]
        for i in range(d.ncon):
            c = d.contact[i]
            a = self.m.body(self.m.geom_bodyid[c.geom1]).name
            b = self.m.body(self.m.geom_bodyid[c.geom2]).name
            for u, v in ((a, b), (b, a)):
                if (u.startswith("right_shoulder") or u.startswith("right_elbow")
                        or u.startswith("right_wrist") or u.startswith("right_hand")) \
                        and any(v.startswith(o) for o in other) and c.dist < 0:
                    return True
        return False

    def lowest(self, q, hand):
        self.fk(q, hand)
        best = 9.0
        pt = None
        for g, V in self.hand_geoms:
            W = V @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
            i = np.argmin(W[:, 2])
            if W[i, 2] < best:
                best, pt = W[i, 2], W[i]
        return best, pt.copy()

    # ------------------------------------------------------------ state
    def qm(self):
        return np.array(self.obs["qpos"][:7])

    def q_true(self):
        return self.qm() - self.off * SHOULDER

    def q_cmd(self):
        return self.cmd - self.off * SHOULDER

    def pose(self):
        return self.fk(self.q_true(), self.obs["qpos"][7:])

    def cube(self):
        return np.array(self.obs["blocks"][self.task["target"]]["pos"])

    def action(self):
        return np.r_[self.cmd, self.closure]

    # ------------------------------------------------------------ primitives
    # Each primitive is a generator: it yields actions and resumes with a new obs.
    def step(self):
        yield self.action()

    def wait(self, seconds):
        for _ in range(int(round(seconds / 0.04))):
            yield self.action()

    def follow(self, path, rate):
        """path: list of true-space joint vectors. rate: max joint step (rad)."""
        prev = self.q_cmd()
        for q in path:
            n = max(1, int(np.ceil(np.abs(q - prev).max() / rate - 1e-6)))
            for i in range(1, n + 1):
                self.cmd = prev + (q - prev) * i / n + self.off * SHOULDER
                yield self.action()
            prev = q

    def settle(self, goal_true, tol=0.012, timeout=1.6):
        goal = goal_true + self.off * SHOULDER
        corr = np.zeros(7)
        for k in range(int(timeout / 0.04)):
            err = goal - self.qm()
            vel = np.abs(self.obs["qvel"][:7]).max()
            if np.abs(err).max() < tol and vel < 0.08:
                return
            # integral action once the commands have had time to take effect
            if k > 12 and vel < 0.15:
                corr = np.clip(corr + 0.05 * err, -0.25, 0.25)
                self.cmd = goal + corr
            yield self.action()

    def line(self, p1, R1, speed, rate=0.06):
        """Cartesian straight line from the currently commanded pose."""
        q = self.q_cmd()
        p0, R0 = self.fk(q)
        dist = np.linalg.norm(p1 - p0)
        ang = np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1))
        n = max(1, int(np.ceil(max(dist / (speed * 0.04), ang / 0.06))))
        path = []
        for i in range(1, n + 1):
            a = i / n
            U, _, Vt = np.linalg.svd((1 - a) * R0 + a * R1)
            q, _ = self.ik(p0 + a * (p1 - p0), U @ Vt, q, 30 if i < n else 80)
            path.append(q)
        yield from self.follow(path, rate)

    # ------------------------------------------------------------ calibration
    def probe_spot(self):
        """A free point on the table for the thumb tip."""
        tgt = self.cube()[:2]
        cubes = [np.array(b["pos"][:2]) for b in self.obs["blocks"].values()]
        bins = [np.array(v) for v in self.r.bin_xy.values()]
        cands = []
        # The hand may really be ~4 cm ahead of or behind where it reports, so stay
        # clear of the table's near edge and of cubes along x.
        for x in np.arange(0.19, 0.345, 0.015):
            for y in np.arange(-0.435, -0.09, 0.015):
                p = np.array([x, y])
                dc = min(np.hypot(max(abs(p[0] - c[0]) - 0.035, 0.0), p[1] - c[1]) for c in cubes)
                db = min(np.abs(p - b).max() for b in bins) - 0.067
                if dc < 0.062 or db < 0.04:
                    continue
                # prefer roomy spots near the target, away from the torso
                score = (0.5 * np.linalg.norm(p - tgt) - min(dc, 0.1) - 0.3 * min(db, 0.08)
                         + 1.5 * max(y + 0.19, 0.0))
                cands.append((score, x, y))
        tip = np.array([-0.047, 0.028, 0.0])
        start = self.q_true()
        cands = sorted(cands)
        spread = []   # thin out so that different regions get tried
        for c in cands:
            if all(np.hypot(c[1] - o[1], c[2] - o[2]) > 0.025 for o in spread):
                spread.append(c)
        for psi in np.radians([0, -20, -45, 20]):
            R = site_rot(psi)
            for _, x, y in spread[:25]:
                base = np.array([x, y, self.table]) - R @ tip
                # cheap rejection: the full depth of the sweep must be reachable
                if self.ik(base + [0, 0, -0.055], R, self.r.home_arm, 60)[1] > 0.006:
                    continue
                q_top, err = self.ik(base + [0, 0, 0.15], R, self.r.home_arm, 150)
                ok = err < 0.004 and not any(
                    self.collides(start + a * (q_top - start)) for a in np.linspace(0.2, 1.0, 9))
                q = q_top
                for z in (0.11, 0.07, 0.035, 0.0, -0.03, -0.055):
                    if not ok:
                        break
                    q, err = self.ik(base + [0, 0, z], R, q, 60)
                    ok = err < 0.006 and not self.collides(q)
                if ok:
                    return np.array([x, y]), q_top, R
        R = site_rot(np.radians(-20))
        p = np.array(cands[0][1:]) if cands else np.array([0.2, -0.38])
        base = np.array([p[0], p[1], self.table]) - R @ tip
        return p, self.ik(base + [0, 0, 0.15], R, self.r.home_arm, 150)[0], R

    def residual(self, prev):
        """Arm motion not explained by free-space servo dynamics (i.e. contact)."""
        m, pm, r, o = self.m, self.pm, self.r, self.obs
        pm.qpos[:] = prev["kin"].qpos
        pm.qvel[:] = prev["kin"].qvel
        pm.ctrl[self.act_ids[:7]] = o["arm_target"]
        pm.ctrl[self.act_ids[7:]] = prev["qpos"][7:]
        flags = m.opt.disableflags
        m.opt.disableflags = flags | mujoco.mjtDisableBit.mjDSBL_CONTACT
        mujoco.mj_step(m, pm, int(round(r.control_dt / m.opt.timestep)))
        m.opt.disableflags = flags
        return np.array(o["qpos"][:7]) - pm.qpos[r.arm_qpos_adr]

    def calibrate(self):
        spot, q_top, R = self.probe_spot()
        # thumb tip relative to the grasp site for the open hand
        tip = np.array([-0.047, 0.028, 0.0])
        base = np.array([spot[0], spot[1], self.table]) - R @ tip
        hi = base + [0, 0, 0.07]
        self.closure = 0.3   # briefly curl the fingers to see whether they work
        yield from self.follow([q_top], 0.065)
        for _ in range(30):
            if self.obs["closure"] > 0.29 and self.obs["t"] > 0.9:
                break
            yield from self.step()
        hq = self.obs["qpos"][7:]
        self.limp_index = hq[3] < 0.3 and hq[4] < 0.1
        self.limp_middle = hq[5] < 0.3 and hq[6] < 0.1
        log("hand q", np.round(hq, 2), "limp index", self.limp_index, "middle", self.limp_middle)
        self.closure = 0.0
        yield from self.line(hi, R, 0.2)
        q_hi = self.q_cmd()
        yield from self.settle(q_hi, tol=0.006)

        # guarded descent
        low = base + [0, 0, -0.055]
        q = q_hi
        path = []
        for i in range(1, 45):
            q, _ = self.ik(hi + (low - hi) * i / 44, R, q, 20)
            path.append(q)
        prev = self.obs
        cubes0 = {n: np.array(b["pos"]) for n, b in self.obs["blocks"].items()}
        hist = []
        hit = None
        for wp in path + [path[-1]] * 14:
            self.cmd = wp + self.off * SHOULDER
            yield self.action()
            res = self.residual(prev)[:4]
            prev = self.obs
            hist.append(res)
            if len(hist) <= 5:
                continue
            past = np.array(hist[-12:-2])
            med = np.median(past, axis=0)
            noise = np.median(np.abs(past - med), axis=0).max()
            thr = max(0.0012, 6 * noise)
            dev = np.abs(res - med).max()
            if dev > thr:
                if hit is None:
                    hit = (self.qm(), np.array(self.obs["qpos"][7:]), self.obs["t"])
                    if noise < 0.0002:
                        break
                elif dev > 1.2 * thr:
                    break
            else:
                hit = None
        off = 0.0
        if hit is not None:
            qm_hit, hq, t_hit = hit
            for _ in range(6):
                z0, _pt = self.lowest(qm_hit - off * SHOULDER, hq)
                z1, _pt = self.lowest(qm_hit - (off + 0.01) * SHOULDER, hq)
                slope = (z1 - z0) / 0.01
                if abs(slope) < 0.05:
                    break
                off = np.clip(off - (z0 - self.table) / slope, -0.22, 0.22)
            z_nom, pt = self.lowest(qm_hit, hq)
            log("probe hit t=%.2f nominal low z=%.4f at" % (t_hit, z_nom),
                np.round(pt, 3), "offset deg", np.degrees(off))
        else:
            qm_hit = self.qm()
            # reached well below where the table should be and met nothing:
            # the hand is higher than it reports
            if self.lowest(qm_hit, np.array(self.obs["qpos"][7:]))[0] < self.table - 0.045:
                off = np.radians(8)
            log("probe: no contact")
        # lift straight up before applying the correction
        self.cmd = qm_hit.copy()
        p_hit, _R = self.fk(qm_hit)
        q_up, _err = self.ik(p_hit + [0, 0, 0.1], R, qm_hit, 100)
        yield from self.follow([q_up], 0.065)
        # a cube that moved means the hand met it rather than the table
        bumped = any(np.linalg.norm(np.array(b["pos"]) - cubes0[n]) > 0.004
                     for n, b in self.obs["blocks"].items())
        rejected = bumped or abs(off) > np.radians(11) or (
            hit is not None and self.collides(qm_hit - off * SHOULDER, env=False)
            and self.collides(qm_hit, env=False))
        if rejected:
            log("probe rejected", bumped, np.degrees(off))
        else:
            if abs(off) < np.radians(2.5):
                off = 0.0
            elif abs(abs(off) - np.radians(8)) < np.radians(1.2):
                off = np.sign(off) * np.radians(8)
            self.off = off
        log("using offset deg", np.degrees(self.off))
        return not rejected

    # ------------------------------------------------------------ pick / place
    def grasp_rel(self, attempt):
        """Desired cube centre in the grasp-site frame."""
        rel = np.array([0.006, 0.004, 0.0])
        if self.limp_index:
            rel[2] = -0.013
        elif self.limp_middle:
            rel[2] = 0.013
        jitter = [(0, 0, 0), (0, 0, -0.012), (0.01, 0, 0.0), (-0.008, 0.004, 0.008)]
        return rel + np.array(jitter[attempt % len(jitter)])

    def pick(self, attempt):
        cube = self.cube()
        yaw = self.obs["blocks"][self.task["target"]]["yaw"]
        rel = self.grasp_rel(attempt)
        base = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        prefs = [(base, 0.02 * abs(base))]
        for k in (-1, 1, 2):
            psi = base + k * np.pi / 2
            psi = (psi + np.pi) % (2 * np.pi) - np.pi
            prefs.append((psi, 0.05 + 0.02 * abs(psi)))
        best = None
        for psi, cost in sorted(prefs, key=lambda v: v[1]):
            R = site_rot(psi)
            g = cube - R @ rel
            q = self.r.home_arm
            e, hit, qa = 0.0, False, None
            for p in (g + [0, 0, 0.09], g + [0, 0, 0.04], g + [0, 0, 0.02], g):
                q, err = self.ik(p, R, q, 150 if qa is None else 60)
                qa = q if qa is None else qa
                e = max(e, err)
                hit = hit or self.collides(q)
            # the closing fingers sweep ahead of the cube: keep them off walls and cubes
            hit = hit or self.collides(q, curl=0.12) or self.collides(q, curl=0.25)
            score = max(e - 0.004, 0) * 100 + cost + (0.5 if hit else 0)
            if best is None or score < best[0]:
                best = (score, psi, e, qa, hit)
            if score < 0.04:
                break
        _, psi, e, q_above, hit = best
        R = site_rot(psi)
        grasp = cube - R @ rel
        above = grasp + [0, 0, 0.09]
        log("pick t=%.2f psi=%.0f err=%.4f hit=%s cube" % (self.obs["t"], np.degrees(psi), e, hit),
            np.round(cube, 3))
        self.closure = 0.0
        # rise first if we are low, then travel in joint space
        p_now, R_now = self.fk(self.q_cmd())
        safe = self.table + 0.16
        if p_now[2] < safe - 0.02 and np.linalg.norm(p_now[:2] - above[:2]) > 0.06:
            yield from self.line(np.array([p_now[0], p_now[1], safe]), R_now, 0.25)
        yield from self.follow([q_above], 0.055)
        yield from self.settle(q_above, tol=0.008)
        # follow the cube if it has moved
        grasp = self.cube() - R @ rel
        yield from self.line(grasp + [0, 0, 0.09], R, 0.1)
        yield from self.line(grasp + [0, 0, 0.02], R, 0.2)
        yield from self.line(grasp, R, 0.08)
        yield from self.settle(self.q_cmd(), tol=0.006, timeout=1.4)
        p, _R = self.pose()
        log("at grasp t=%.2f site" % self.obs["t"], np.round(p, 3), "want", np.round(grasp, 3),
            "cube", np.round(self.cube(), 3))
        # close
        for c in np.linspace(0.1, 1.0, 14):
            self.closure = float(c)
            yield from self.step()
        for _ in range(40):
            if self.obs["closure"] > 0.99:
                break
            yield from self.step()
        yield from self.wait(0.3)
        log("closed t=%.2f hand" % self.obs["t"], np.round(self.obs["qpos"][7:], 2),
            "cube", np.round(self.cube(), 3))
        # lift
        p0, _R = self.fk(self.q_cmd())
        z0 = self.cube()[2]
        yield from self.line(p0 + [0, 0, 0.13], R, 0.18)
        yield from self.settle(self.q_cmd(), tol=0.015, timeout=0.9)
        ok = self.cube()[2] > z0 + 0.07
        log("lifted", ok, "cube", np.round(self.cube(), 3))
        return ok, psi

    def holding(self):
        p, _R = self.pose()
        return np.linalg.norm(self.cube() - p) < 0.06

    def place(self, psi_grasp):
        binxy = np.array(self.r.bin_xy[self.task["destination"]])
        carry_z = self.table + 0.14
        p, R = self.pose()
        rel = R.T @ (self.cube() - p)
        prefs = []
        for psi in [psi_grasp] + list(np.radians([0, -22, 22, -45, 45, 33, -65, 65, 90])):
            prefs.append((psi, 0.01 * abs(psi - psi_grasp) + 0.005 * abs(psi)))
        best = None
        start = self.q_cmd()
        for psi, cost in sorted(prefs, key=lambda v: v[1]):
            Rg = site_rot(psi)
            want = np.array([binxy[0], binxy[1], carry_z]) - Rg @ rel
            q_carry, e = self.ik(want, Rg, self.r.home_arm, 150)
            hit = any(self.collides(start + a * (q_carry - start), env=False) for a in (0.33, 0.66))
            hit = hit or self.collides(q_carry)
            q = q_carry
            for z in (self.table + 0.11, self.table + 0.065):
                q, err = self.ik(np.array([binxy[0], binxy[1], z]) - Rg @ rel, Rg, q, 60)
                e = max(e, err)
                hit = hit or self.collides(q, env=False)
            score = max(e - 0.004, 0) * 100 + cost + (0.5 if hit else 0)
            if best is None or score < best[0]:
                best = (score, psi, e, q_carry, hit)
            if score < 0.02:
                break
        _, psi, e, q_carry, hit = best
        Rg = site_rot(psi)
        log("place t=%.2f psi=%.0f err=%.4f hit=%s rel" % (self.obs["t"], np.degrees(psi), e, hit),
            np.round(rel, 3))
        yield from self.follow([q_carry], 0.05)
        yield from self.settle(q_carry, tol=0.02, timeout=1.0)
        if not self.holding():
            return False
        # visual servoing on the cube position
        adj = np.zeros(3)
        for z, speed, tol in ((carry_z - 0.03, 0.12, 0.012), (self.table + 0.065, 0.14, 0.018)):
            p, R = self.pose()
            rel = R.T @ (self.cube() - p)
            want = np.array([binxy[0], binxy[1], z])
            yield from self.line(want - Rg @ rel + adj, Rg, speed)
            yield from self.settle(self.q_cmd(), tol=0.008, timeout=1.0)
            if not self.holding():
                return False
            err = want - self.cube()
            log("servo t=%.2f err" % self.obs["t"], np.round(err, 3))
            if np.linalg.norm(err[:2]) > tol:
                p_cmd, _R = self.fk(self.q_cmd())
                adj = adj + np.clip(err, -0.06, 0.06)
                yield from self.line(p_cmd + np.clip(err, -0.06, 0.06), Rg, 0.1)
                yield from self.settle(self.q_cmd(), tol=0.008, timeout=1.0)
        log("release t=%.2f cube" % self.obs["t"], np.round(self.cube(), 3))
        for c in np.linspace(0.85, 0.0, 10):
            self.closure = float(c)
            yield from self.step()
        for _ in range(30):
            if self.obs["closure"] < 0.02:
                break
            yield from self.step()
        yield from self.wait(0.2)
        p, R = self.fk(self.q_cmd())
        yield from self.line(p + [0, 0, 0.1], R, 0.15)
        yield from self.wait(1.0)
        return True

    def in_bin(self):
        c = self.cube()
        b = np.array(self.r.bin_xy[self.task["destination"]])
        return np.abs(c[:2] - b).max() < self.r.bin_inner_half_size and c[2] < self.table + 0.05

    def script(self, calibrate=True):
        if calibrate:
            self.table = min(b["pos"][2] for b in self.obs["blocks"].values()) - self.r.block_half_size
            good = yield from self.calibrate()
            if not good:
                yield from self.calibrate()
        attempt = 0
        reprobed = False
        while True:
            if not self.in_bin():
                ok, psi = yield from self.pick(attempt)
                if ok:
                    yield from self.place(psi)
                else:
                    self.closure = 0.0
                    yield from self.wait(0.4)
                    p, R = self.fk(self.q_cmd())
                    yield from self.line(p + [0, 0, 0.08], R, 0.2)
                    # repeated misses: the hand may not be where we think it is
                    if attempt >= 1 and not reprobed and self.obs["t"] < 14.0:
                        reprobed = True
                        yield from self.calibrate()
                attempt += 1
            else:
                self.closure = 0.0
                yield from self.wait(0.5)

    def act(self, obs):
        self.obs = obs
        if self.gen is None:
            self.cmd = np.array(obs["arm_target"], float)
            self.gen = self.script()
        try:
            return next(self.gen)
        except Exception as e:  # never crash
            log("error", repr(e))
            self.gen = self.script(calibrate=False)
            return self.action()
