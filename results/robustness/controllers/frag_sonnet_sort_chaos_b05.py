import numpy as np
import mujoco

DOWN = np.array([0.0, 0.0, -1.0])
FAULT_OFF = np.radians(8.0)
# a comfortable palm-down arm posture, used to keep the IK on one branch
NAT = np.array([0.3, -0.4, -0.1, 0.0, -1.2, -0.3, 0.0])


def grasp_R(a):
    """Palm-down site orientation; x (thumb->fingers) points at heading a."""
    x = np.array([np.cos(a), np.sin(a), 0.0])
    y = DOWN
    return np.column_stack([x, y, np.cross(x, y)])


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def expmap(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Kin:
    def __init__(self, robot):
        m = robot.model
        self.m = m
        self.d = mujoco.MjData(m)
        self.d.qpos[:] = m.qpos0
        self.aq = np.array(robot.arm_qpos_adr)
        self.hq = np.array(robot.hand_qpos_adr)
        self.ad = np.array(robot.arm_dof_adr)
        self.sid = m.site(robot.grasp_site).id
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros((3, m.nv))
        # collision vertices of the right hand (for lowest point)
        self.geoms = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if not name.startswith("right_") or not ("hand" in name or "wrist" in name):
                continue
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]].copy()
            else:
                s = m.geom_size[g]
                v = np.array([[i * s[0], j * s[1], k * s[2]]
                              for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
            self.geoms.append((g, v))

    def set(self, q, hand=None):
        self.d.qpos[self.aq] = q
        if hand is not None:
            self.d.qpos[self.hq] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def self_collision(self, q):
        """True if the right arm would run into the torso."""
        self.d.qpos[self.aq] = q
        mujoco.mj_fwdPosition(self.m, self.d)
        m = self.m
        for k in range(self.d.ncon):
            c = self.d.contact[k]
            a = m.body(m.geom_bodyid[c.geom1]).name
            b = m.body(m.geom_bodyid[c.geom2]).name
            if (a.startswith("right_") and b.startswith(("torso", "pelvis", "waist"))) or \
               (b.startswith("right_") and a.startswith(("torso", "pelvis", "waist"))):
                return True
        return False

    def fk(self, q, hand=None):
        self.set(q, hand)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def min_z(self, q, hand):
        self.set(q, hand)
        lo = 10.0
        for g, v in self.geoms:
            z = self.d.geom_xpos[g][2] + v @ self.d.geom_xmat[g].reshape(3, 3)[2]
            lo = min(lo, z.min())
        return lo

    def ik(self, pos, R, seed, lo, hi, ref=None, iters=60, wr=0.3):
        q = np.clip(np.array(seed, float), lo, hi)
        ref = q.copy() if ref is None else ref
        err = np.zeros(6)
        for it in range(iters):
            p, Rc = self.fk(q)
            err[:3] = pos - p
            err[3:] = wr * rotvec(R @ Rc.T)
            if np.linalg.norm(err[:3]) < 1e-3 and np.linalg.norm(err[3:]) < 3e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
            J = np.vstack([self.jp[:, self.ad], wr * self.jr[:, self.ad]])
            A = J @ J.T + 2e-4 * np.eye(6)
            step = J.T @ np.linalg.solve(A, err)
            N = np.eye(7) - J.T @ np.linalg.solve(A, J)
            step += N @ (0.1 * (ref - q))
            n = np.abs(step).max()
            if n > 0.25:
                step *= 0.25 / n
            q = np.clip(q + step, lo, hi)
        p, Rc = self.fk(q)
        e = np.linalg.norm(pos - p) + 0.1 * np.linalg.norm(rotvec(R @ Rc.T))
        return q, e


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.kin = Kin(robot)
        self.target = task["target"]
        self.dest = task["destination"]
        self.others = [c for c in ("red", "green", "blue") if c != self.target]
        self.home = np.array(robot.home_arm, float)
        self.cmd = self.home.copy()     # in the robot's (sensed) joint coordinates
        self.clo = 0.0
        self.off = 0.0                  # estimated shoulder-pitch sensor error
        self.limp = None
        self.table = robot.table_height
        self.obs = None
        self.gen = None
        self.hist = []
        self.vhist = []
        self.qhist = []

    # ------------------------------------------------------------------ plumbing
    def act(self, obs):
        self.obs = obs
        self.hist.append({c: obs["blocks"][c]["pos"].copy() for c in obs["blocks"]})
        self.hist = self.hist[-8:]
        self.vhist = self.vhist[-7:] + [np.array(obs["qvel"][:7])]
        self.qhist = self.qhist[-7:] + [np.array(obs["qpos"][:7])]
        if self.gen is None:
            self.gen = self.script()
        try:
            return next(self.gen)
        except StopIteration:
            return np.r_[self.cmd, self.clo]
        except Exception as ex:          # never crash: hold still, then start over
            print("error", repr(ex))
            self.gen = None
            return np.r_[self.cmd, self.clo]

    def step(self):
        yield np.r_[self.cmd, self.clo]

    def wait(self, n):
        for _ in range(n):
            yield from self.step()

    def bpos(self, c=None):
        c = c or self.target
        return np.median([h[c] for h in self.hist[-5:]], axis=0)

    @property
    def offv(self):
        v = np.zeros(7)
        v[0] = self.off
        return v

    @property
    def lo(self):
        return self.r.arm_lower - self.offv

    @property
    def hi(self):
        h = self.r.arm_upper - self.offv
        h[1] = 0.08     # further inwards the shoulder hits the torso
        return h

    def q_true(self):
        return self.obs["qpos"][:7] - self.offv

    def hand_q(self):
        return self.obs["qpos"][7:]

    def site(self):
        return self.kin.fk(self.q_true(), self.hand_q())

    def settle(self, max_steps=50, vtol=0.04):
        arrived = 0
        for i in range(max_steps):
            yield from self.step()
            o = self.obs
            if (np.abs(o["arm_target"] - self.cmd).max() < 4e-3
                    and abs(o["closure"] - self.clo) < 0.02):
                arrived += 1
            # average the velocities: the sensors may be noisy
            v = np.mean(self.vhist[-min(max(arrived, 1), 5):], axis=0)
            if (arrived >= 2 and np.abs(v).max() < vtol) or arrived >= 14:
                break

    # ------------------------------------------------------------------ motion
    def solve(self, pos, R, seed=None):
        """IK from several seeds; returns (q_true, error)."""
        seeds = [NAT if seed is None else seed, NAT, self.cmd - self.offv,
                 np.array([-0.2, -0.8, -0.3, 0.6, -1.2, -0.8, -0.4]),
                 np.array([0.3, 0.2, 0.2, -0.2, -1.5, -0.2, 0.0])]
        best = None
        for s in seeds:
            q, e = self.kin.ik(pos, R, s, self.lo, self.hi, ref=NAT, iters=80)
            score = e + 0.004 * np.linalg.norm(q - NAT)
            bad = self.kin.self_collision(q)
            if bad:
                score += 1.0
                e += 0.2
            if best is None or score < best[2]:
                best = (q, e, score)
            if e < 0.003 and np.linalg.norm(q - NAT) < 1.5:
                break
        return best[0], best[1]

    def move(self, pos, R, vmax=0.35, wmax=2.0, q_goal=None):
        """Straight Cartesian move of the grasp site from the commanded pose.
        Falls back to a joint-space move if the line cannot be followed."""
        q0 = self.cmd - self.offv
        p0, R0 = self.kin.fk(q0)
        if q_goal is None:
            q_goal, _ = self.solve(pos, R)
        rv = rotvec(R @ R0.T)
        dist = np.linalg.norm(pos - p0)
        T = max(1.7 * dist / vmax, 1.7 * np.linalg.norm(rv) / wmax, 0.2)
        n = max(int(np.ceil(T / self.r.control_dt)), 2)
        q = q0.copy()
        path = []
        worst = 0.0
        jump = 0.0
        for i in range(1, n + 1):
            t = i / n
            s = t * t * t * (10 - 15 * t + 6 * t * t)
            p = p0 + s * (pos - p0)
            Rs = expmap(s * rv) @ R0
            ref = q0 + s * (q_goal - q0)
            qn, e = self.kin.ik(p, Rs, q, self.lo, self.hi, ref=ref, iters=10)
            worst = max(worst, e)
            jump = max(jump, np.abs(qn - q).max())
            q = qn
            path.append(q)
        qf, e = self.kin.ik(pos, R, q, self.lo, self.hi, ref=q_goal, iters=40)
        path.append(qf)
        if worst > 0.025 or jump > 0.3 or e > 0.006:
            qg, eg = self.kin.ik(pos, R, q_goal, self.lo, self.hi, iters=40)
            T = max(T, 1.9 * np.abs(qg - q0).max() / 1.5)
            n = max(int(np.ceil(T / self.r.control_dt)), 2)
            path = []
            for i in range(1, n + 1):
                t = i / n
                s = t * t * t * (10 - 15 * t + 6 * t * t)
                path.append(q0 + s * (qg - q0))
        for q in path:
            yield from self.goto_joint(q + self.offv)

    def goto_joint(self, target):
        target = np.clip(target, self.r.arm_lower, self.r.arm_upper)
        while True:
            d = target - self.cmd
            m = np.abs(d).max()
            self.cmd = self.cmd + d * min(1.0, 0.075 / max(m, 1e-9))
            yield from self.step()
            if m <= 0.075:
                break

    def set_closure(self, c, rate):
        while abs(self.clo - c) > 1e-6:
            self.clo += float(np.clip(c - self.clo, -rate, rate))
            yield from self.step()

    # ------------------------------------------------------------------ calibration
    def probe_point(self):
        """A clear table spot near the target for touching down with the thumb."""
        blocks = [self.bpos(c) for c in ("red", "green", "blue")]
        tgt = self.bpos()
        best = None
        R = grasp_R(0.2)
        h = R[:, 0]
        # (x far enough from the table's near edge even if the hand is 5 cm short)
        for x in (0.27, 0.29, 0.31):
            for y in np.arange(-0.43, -0.03, 0.03):
                thumb = np.array([x, y]) - 0.047 * h[:2]
                clear = 1.0
                for b in blocks:
                    d = b[:2] - thumb
                    d[0] = max(abs(d[0]) - 0.05, 0.0)    # unknown hand x
                    clear = min(clear, np.linalg.norm(d))
                travel = np.linalg.norm(np.array([x, y]) - tgt[:2])
                score = min(clear, 0.09) - 0.05 * travel - 0.3 * abs(x - 0.28)
                p = np.array([x, y, 0.93])
                q, e = self.solve(p, R)
                # the whole descent must be reachable
                _, e_low = self.kin.ik(np.array([x, y, 0.74]), R, q, self.lo, self.hi,
                                       ref=NAT, iters=60)
                score -= 3.0 * (e + e_low)
                if best is None or score > best[0]:
                    best = (score, p, q)
        return best[1], best[2], R

    def calibrate(self):
        p, q, R = self.probe_point()
        # finger test: curl the index and middle fingers a little on the way
        self.clo = 0.3
        yield from self.move(p, R, q_goal=q)
        yield from self.settle()
        yield from self.wait(5)
        hq = self.hand_q()
        idx, mid = hq[3], hq[5]
        if idx < 0.55 and mid > 0.6:
            self.limp = "index"
        elif mid < 0.55 and idx > 0.6:
            self.limp = "middle"
        self.clo = 0.0
        # thumb lowest point is ~3 cm below the site; find the hand's true height
        hand_open = np.array([0, 0.25, 0, 0, 0, 0, 0.0])
        reach = self.kin.min_z(self.cmd - self.offv, hand_open)
        p0, _ = self.kin.fk(self.cmd - self.offv)
        below = p0[2] - reach          # site height above the lowest point
        z_start = self.table + below + 0.065
        yield from self.move(np.array([p[0], p[1], z_start]), R, vmax=0.4)
        yield from self.settle()
        # slow continuous descent until the arm stops following
        z_end = self.table + below - 0.08
        q = self.cmd - self.offv
        z = z_start
        base = []
        thumbs = []
        errs4 = []
        hits = 0
        i = 0
        contact = None
        while z > z_end:
            z -= 0.0018
            i += 1
            q, _ = self.kin.ik(np.array([p[0], p[1], z]), R, q, self.lo, self.hi, iters=8)
            yield from self.goto_joint(q + self.offv)
            o = self.obs
            zm = self.kin.fk(o["qpos"][:7])[0][2]
            zt = self.kin.fk(o["arm_target"])[0][2]
            err = zm - zt
            thumbs.append(o["qpos"][7:10].copy())
            errs4.append(err)
            if i <= 10:
                continue
            # the thumb joints are weak: they give way first on contact
            thr = max(0.011, 3.0 * np.std(thumbs[:10], axis=0).max())
            bent = np.abs(np.mean(thumbs[-3:], axis=0) - np.mean(thumbs[:10], axis=0)).max() > thr
            if 14 <= i < 24:
                base.append(err)
            # (averaged, so that sensor noise does not look like a contact)
            stalled = i >= 28 and np.mean(errs4[-5:]) - np.mean(base) \
                > max(0.004, 2.2 * np.std(base))
            hits = hits + 1 if (bent or stalled) else 0
            if hits >= 2:
                contact = (o["qpos"][:7].copy(), o["qpos"][7:].copy())
                break
        if contact is not None:
            qm, hm = contact
            grid = np.radians(np.arange(-14, 14.01, 0.25))
            errs = []
            for d in grid:
                qq = qm.copy()
                qq[0] -= d
                errs.append(abs(self.kin.min_z(qq, hm) - self.table))
            est = grid[int(np.argmin(errs))]
        else:
            est = -FAULT_OFF
        print("probe: contact", contact is not None, "offset estimate deg %.2f" % np.degrees(est),
              "limp", self.limp)
        off = 0.0
        if abs(est) > np.radians(4.5):
            off = np.sign(est) * FAULT_OFF if abs(abs(est) - FAULT_OFF) < np.radians(3) else est
        # go back up (straight) before changing the kinematic correction
        self.cmd = self.obs["arm_target"].copy()
        pc, Rc = self.kin.fk(self.cmd - self.offv)
        self.off = off
        pc, Rc = self.kin.fk(self.cmd - self.offv)
        yield from self.move(np.array([pc[0], pc[1], 0.94]), R, vmax=0.3)

    # ------------------------------------------------------------------ grasp
    def plan_grasp(self, variant):
        b = self.bpos()
        yaw = self.obs["blocks"][self.target]["yaw"]
        others = [self.bpos(c) for c in self.others]
        oz = {"index": 0.015, "middle": -0.015, None: 0.0}[self.limp]
        ox, oy, ozv, k_skip = variant
        cands = []
        # aligned with the cube's faces, or slightly turned to dodge a neighbour
        for k, skew in [(k, s) for s in (0.0, -0.26, 0.26) for k in range(4)]:
            a = yaw + k * np.pi / 2 + skew
            a = (a + np.pi) % (2 * np.pi) - np.pi
            R = grasp_R(a)
            h, w = R[:, 0], R[:, 2]
            p = b + h * ox + w * (oz + ozv) + np.array([0, 0, oy])
            q, e = self.solve(p, R)
            q2, e2 = self.solve(p + np.array([0, 0, 0.09]), R, seed=q)
            pen = 0.0
            for o in others:
                if o[2] > self.table + 0.1:
                    continue
                d = o - b
                u, v = d @ h, d @ w
                # thumb column (reaches the table)
                dt = np.hypot(u + 0.052, v)
                pen += max(0.0, 0.065 - dt) * 3.0
                # finger sweep on the far side
                du = max(0.03 - u, 0, u - 0.11)
                dv = max(abs(v) - 0.035, 0)
                pen += max(0.0, 0.045 - np.hypot(du, dv)) * 4.0
            # bins: the curling fingers and the thumb must not catch a wall
            half = self.r.bin_inner_half_size + self.r.bin_wall_thickness + 0.008
            for centre in self.r.bin_xy.values():
                for u, v in ((0.08, 0.03), (0.08, -0.03), (0.06, 0.03), (0.06, -0.03),
                             (-0.06, 0.0)):
                    pt = b[:2] + u * h[:2] + v * w[:2]
                    depth = half - np.abs(pt - np.array(centre)).max()
                    pen += min(max(depth, 0.0), 0.02) * 2.0
            margin = np.minimum(q - self.lo, self.hi - q).min()
            cost = 4 * (e + e2) + pen + 0.05 * max(0, 0.2 - margin) - 0.008 * np.cos(a - 0.4) \
                + 0.012 * abs(skew) / 0.26
            cands.append((cost, k, a, R, p, q, q2))
        cands.sort(key=lambda c: c[0])
        best = {}
        for c in cands:                 # the best of each of the four faces
            best.setdefault(c[1], c)
        return list(best.values())[min(k_skip, 3)]

    def grasp(self, variant):
        yield from self.set_closure(0.0, 0.1)
        _, _, a, R, p, q, q2 = self.plan_grasp(variant)
        start = self.bpos()
        cur = self.kin.fk(self.cmd - self.offv)[0]
        if cur[2] < 0.93:
            yield from self.move(np.array([cur[0], cur[1], 0.94]),
                                 self.kin.fk(self.cmd - self.offv)[1])
        above = p + np.array([0, 0, 0.095])
        yield from self.move(above, R, q_goal=q2)
        yield from self.move(p + np.array([0, 0, 0.045]), R, vmax=0.25)
        yield from self.settle(20, 0.1)
        if np.linalg.norm(self.bpos()[:2] - start[:2]) > 0.012:
            return False
        yield from self.move(p, R, vmax=0.15)
        yield from self.settle()
        # remove residual tracking error
        pm = self.kin.fk(np.mean(self.qhist[-4:], axis=0) - self.offv, self.hand_q())[0]
        corr = p - pm
        if np.linalg.norm(corr) > 0.004 and np.linalg.norm(corr) < 0.04 \
                and np.linalg.norm(self.bpos() - start) < 0.01:
            yield from self.move(p + corr, R, vmax=0.1)
            yield from self.settle()
        yield from self.set_closure(1.0, 0.06)
        yield from self.settle()
        yield from self.wait(5)
        # lift
        cur = self.kin.fk(self.cmd - self.offv)[0]
        yield from self.move(np.array([cur[0], cur[1], cur[2] + 0.11]), R, vmax=0.25)
        yield from self.settle(25, 0.08)
        ok = self.holding()
        print("grasp variant", variant, "heading %.0f" % np.degrees(a), "ok", ok,
              "cube", np.round(self.bpos(), 3), "t %.1f" % self.obs["t"])
        return ok

    def holding(self):
        b = self.bpos()
        p, _ = self.site()
        return b[2] > self.table + 0.065 and np.linalg.norm(b - p) < 0.085

    # ------------------------------------------------------------------ place
    def place(self):
        binxy = np.array(self.r.bin_xy[self.dest])
        ps, Rs = self.site()
        pc, Rc = self.kin.fk(self.cmd - self.offv)
        rel = Rs.T @ (self.bpos() - ps)      # cube in the hand frame
        a0 = np.arctan2(Rc[1, 0], Rc[0, 0])
        hi_z = 0.925
        best = None
        for da in (0.0, -0.5, 0.5, -1.0, 1.0, -1.6, 1.6, 2.4, -2.4, 3.14):
            R = grasp_R(a0 + da)
            goal = np.array([binxy[0], binxy[1], hi_z]) - R @ rel
            q, e = self.solve(goal, R)
            q2, e2 = self.solve(goal - np.array([0, 0, 0.07]), R, seed=q)
            cost = 4 * (e + e2) + 0.004 * abs(da)
            if best is None or cost < best[0]:
                best = (cost, R, goal, q)
            if e + e2 < 0.006:
                break
        _, R, goal, q = best
        # lift high enough to clear walls and cubes, then travel
        cur = self.kin.fk(self.cmd - self.offv)[0]
        need = hi_z - (self.bpos()[2] - cur[2])
        if cur[2] < need - 0.01:
            yield from self.move(np.array([cur[0], cur[1], need]), Rc, vmax=0.25)
        yield from self.move(goal, R, vmax=0.35, wmax=1.6, q_goal=q)
        yield from self.settle()
        if not self.holding():
            return False
        # visual servoing on the true cube position
        cmd_pos = goal.copy()
        for z, tol in ((hi_z, 0.02), (0.85, 0.01)):
            want = np.array([binxy[0], binxy[1], z])
            if z < hi_z:
                err = want - self.bpos()
                cmd_pos = cmd_pos + np.array([err[0], err[1], err[2]])
                yield from self.move(cmd_pos, R, vmax=0.15)
                yield from self.settle()
            for _ in range(2):
                err = want - self.bpos()
                if np.linalg.norm(err[:2]) < tol and abs(err[2]) < 0.012:
                    break
                if not self.holding() and z == hi_z:
                    return False
                err = np.clip(err, -0.08, 0.08)
                cmd_pos = goal + np.clip(cmd_pos + err - goal,
                                         [-0.08, -0.08, -0.15], [0.08, 0.08, 0.08])
                yield from self.move(cmd_pos, R, vmax=0.12)
                yield from self.settle()
        print("release: cube", np.round(self.bpos(), 3), "bin", binxy, "t %.1f" % self.obs["t"])
        yield from self.set_closure(0.0, 0.07)
        yield from self.settle(25)
        yield from self.wait(4)
        cur = self.kin.fk(self.cmd - self.offv)[0]
        yield from self.move(cur - R[:, 0] * 0.008 + np.array([0, 0, 0.1]), R, vmax=0.2)
        yield from self.wait(15)
        return self.in_bin()

    def in_bin(self):
        b = self.bpos()
        d = np.abs(b[:2] - np.array(self.r.bin_xy[self.dest]))
        return d.max() < self.r.bin_inner_half_size and b[2] < self.table + self.r.bin_wall_height

    # ------------------------------------------------------------------ main
    def script(self):
        yield from self.calibrate()
        # (along fingers, up, sideways, rank of approach heading)
        variants = [(-0.006, 0.008, 0.0, 0), (-0.004, 0.002, 0.0, 0), (-0.006, 0.008, 0.0, 1),
                    (0.004, 0.004, 0.0, 0), (-0.012, 0.0, 0.0, 1), (-0.006, 0.008, 0.012, 0),
                    (-0.006, 0.008, -0.012, 0)]
        for i in range(30):
            v = variants[i % len(variants)]
            ok = yield from self.grasp(v)
            if ok:
                done = yield from self.place()
                print("placed", done, "t %.1f" % self.obs["t"])
                if done:
                    yield from self.wait(60)
