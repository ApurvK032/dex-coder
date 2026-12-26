import numpy as np
import mujoco

DT = 0.04
BIAS8 = np.radians(8.0)


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)
    if s < 1e-9:
        if c > 0:
            return np.zeros(3)
        w, V = np.linalg.eigh(R)
        return V[:, -1] * a
    return v / s * a


def expmap(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def smooth(s):
    return s * s * (3 - 2 * s)


class Controller:
    REL = "ramp"
    SHIFT = 0.0
    LIFT = 0.012

    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        m = self.m = robot.model
        self.d = mujoco.MjData(m)
        self.sid = m.site(robot.grasp_site).id
        self.qa = np.array(robot.arm_qpos_adr)
        self.va = np.array(robot.arm_dof_adr)
        self.ha = np.array(robot.hand_qpos_adr)
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.table = robot.table_height
        self.h = robot.block_half_size
        self.bias = 0.0  # true shoulder pitch = measured + bias
        self.cmd = np.array(robot.home_arm, float)
        self.ccmd = 0.0
        self.limp = None  # "index" or "middle" if that finger is dead
        self.probed_ok = False
        self.delayed = False
        self.handq = np.array([0, 0.25, 0, 0, 0, 0, 0.0])
        # geometry of the right arm
        names = [m.body(i).name for i in range(m.nbody)]
        keys = ("right_shoulder_yaw", "right_elbow", "right_wrist", "right_hand")
        self.arm_bodies = {i for i, n in enumerate(names) if n.startswith(keys)}
        self.robot_bodies = {i for i, n in enumerate(names) if n.startswith("right_")}
        self.geoms = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in self.arm_bodies and (m.geom_contype[g] or m.geom_conaffinity[g]):
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = m.geom_dataid[g]
                    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                    v = np.array(m.mesh_vert[a:a + n])
                else:
                    s = m.geom_size[g]
                    v = np.array([[i, j, k] for i in (-s[0], s[0]) for j in (-s[1], s[1])
                                  for k in (-s[2], s[2])])
                self.geoms.append((g, v))
        self.log = []
        self.obs = None
        self.gen = None

    # ------------------------------------------------------------ kinematics
    def true_q(self, q):
        q = np.array(q, float)
        q[0] += self.bias
        return q

    def fk(self, qt, handq=None):
        d = self.d
        d.qpos[self.qa] = qt
        d.qpos[self.ha] = self.handq if handq is None else handq
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def lowest(self, qt, handq=None):
        self.fk(qt, handq)
        d = self.d
        return min((d.geom_xpos[g][2] + (v @ d.geom_xmat[g].reshape(3, 3)[2]).min())
                   for g, v in self.geoms)

    def ik(self, pos, R, q0, iters=80):
        """pos, R in world; q0 and result are true joint angles."""
        q = np.array(q0, float)
        lo = self.lo.copy()
        hi = self.hi.copy()
        lo[0] += self.bias
        hi[0] += self.bias
        ref = self.true_q(self.r.home_arm)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        err = 9.0
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = rotvec(R @ Rc.T)
            err = np.linalg.norm(ep) + 0.1 * np.linalg.norm(er)
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.va], 0.2 * jr[:, self.va]])
            e = np.concatenate([ep, 0.2 * er])
            n = np.linalg.norm(e)
            if n > 0.15:
                e *= 0.15 / n
            lam = 1e-5 + 1e-2 * min(n, 0.1) ** 2
            free = np.ones(7)
            for _k in range(3):
                Jf = J * free
                Jp = Jf.T @ np.linalg.inv(Jf @ Jf.T + lam * np.eye(6))
                dq = Jp @ e
                post = np.array([0.04, 0.15, 0.04, 0.02, 0.03, 0.03, 0.03]) * (ref - q) + 0.02 * (np.asarray(q0) - q)
                dq += free * ((np.eye(7) - Jp @ Jf) @ (free * post))
                stuck = ((q + dq < lo - 1e-9) & (q <= lo + 1e-6)) | ((q + dq > hi + 1e-9) & (q >= hi - 1e-6))
                if not (stuck & (free > 0)).any():
                    break
                free[stuck] = 0
            q = np.clip(q + dq, lo, hi)
        return q, err

    def path_clear(self, q0, q1, handq, blocks, margin=0.012, ignore=()):
        for s in np.linspace(0.05, 0.95, 14):
            if self.collides(q0 + (q1 - q0) * s, handq, blocks, margin, ignore):
                return False
        return True

    def collides(self, qt, handq, blocks, margin=0.004, ignore=(), skip=()):
        m, d = self.m, self.d
        d.qpos[:] = m.qpos0
        for name, b in blocks.items():
            jid = m.body_jntadr[m.body("block_" + name).id]
            a = m.jnt_qposadr[jid]
            pos = np.array(b["pos"])
            if name in ignore:
                pos = pos + np.array([3.0, 0, 0])
            d.qpos[a:a + 3] = pos
            d.qpos[a + 3:a + 7] = b["quat"]
        d.qpos[self.qa] = qt
        d.qpos[self.ha] = handq
        old = m.geom_margin.copy()
        for g, _ in self.geoms:
            m.geom_margin[g] = margin
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_collision(m, d)
        m.geom_margin[:] = old
        skip = {m.body(x).id for x in skip}
        n = 0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 in self.arm_bodies and b2 not in self.robot_bodies and b2 not in skip) or \
               (b2 in self.arm_bodies and b1 not in self.robot_bodies and b1 not in skip):
                n += 1
        return n

    # ------------------------------------------------------------ primitives
    def step(self):
        """Send current command and wait for the next observation."""
        act = np.concatenate([self.cmd, [self.ccmd]])
        obs = yield act
        self.obs = obs
        return obs

    def set_true(self, qt):
        q = np.array(qt, float)
        q[0] -= self.bias
        q = np.clip(q, self.lo, self.hi)
        self.cmd = self.cmd + np.clip(q - self.cmd, -0.079, 0.079)

    def meas_pose(self):
        return self.fk(self.true_q(self.obs["qpos"][:7]), self.obs["qpos"][7:])

    def cmd_pose(self):
        return self.fk(self.true_q(self.cmd))

    def move_joints(self, qt, speed=1.1):
        q0 = self.true_q(self.cmd)
        n = max(2, int(np.ceil(1.5 * np.abs(qt - q0).max() / (speed * DT))))
        for i in range(1, n + 1):
            self.set_true(q0 + (qt - q0) * smooth(i / n))
            yield from self.step()

    def move_line(self, pos, R, speed=0.2, rot_speed=1.5):
        p0, R0 = self.cmd_pose()
        rv = rotvec(R @ R0.T)
        T = max(np.linalg.norm(pos - p0) / speed, np.linalg.norm(rv) / rot_speed)
        n = max(2, int(np.ceil(1.25 * T / DT)))
        q = self.true_q(self.cmd)
        for i in range(1, n + 1):
            s = i / n
            s = 0.5 * s + 0.5 * smooth(s)
            q, _ = self.ik(p0 + (pos - p0) * s, expmap(rv * s) @ R0, q, 30)
            self.set_true(q)
            yield from self.step()

    def settle(self, extra=2, timeout=1.6):
        calm = 0
        if not self.delayed:
            timeout = min(timeout, 0.8)
        hist = []
        for _ in range(int(timeout / DT)):
            o = yield from self.step()
            # joint positions over a short window (robust to noisy velocities)
            hist.append(np.array(o["qpos"][:7]))
            moving = len(hist) > 2 and np.abs(hist[-1] - hist[-3]).max() > 0.008
            ok = (np.abs(o["arm_target"] - self.cmd).max() < 6e-3
                  and abs(o["closure"] - self.ccmd) < 0.03
                  and (np.abs(o["qvel"][:7]).max() < 0.06 or (len(hist) > 2 and not moving)))
            calm = calm + 1 if ok else 0
            if calm >= extra:
                break

    def set_closure(self, c, T):
        c0 = self.ccmd
        n = max(1, int(T / DT))
        for i in range(1, n + 1):
            self.ccmd = c0 + (c - c0) * i / n
            yield from self.step()

    # ------------------------------------------------------------ planning
    def grasp_R(self, ang, tilt):
        x = np.array([np.cos(ang), np.sin(ang), 0.0])
        y0 = np.array([0, 0, -1.0])
        z0 = np.cross(x, y0)
        y = np.cos(tilt) * y0 + np.sin(tilt) * z0
        return np.column_stack([x, y, np.cross(x, y)])

    def seeds(self):
        home = self.true_q(self.r.home_arm)
        return [home, self.true_q(self.cmd),
                np.array([-0.3, -0.3, 0.0, 0.6, 0.0, 0.0, 0.0]),
                np.array([0.2, -0.5, -0.6, 0.2, 0.0, 0.2, 0.3])]

    def solve(self, pos, R, seeds=None):
        best = None
        for s in (seeds or self.seeds()):
            q, e = self.ik(pos, R, s)
            if best is None or e < best[1]:
                best = (q, e)
            if e < 1e-3:
                break
        return best

    def margin_cost(self, q):
        lo, hi = self.lo.copy(), self.hi.copy()
        lo[0] += self.bias
        hi[0] += self.bias
        m = np.minimum(q - lo, hi - q)
        return np.sum(np.maximum(0, 0.2 - m)) * 3

    def finger_q(self, cl):
        f = min(1.0, cl / 0.5)
        q = np.array([0, 0.25, 0, 1.5 * f, 0.4 * f, 1.5 * f, 0.4 * f])
        if self.limp == "index":
            q[3:5] = 0
        elif self.limp == "middle":
            q[5:7] = 0
        return q

    def cube_offset(self, variant):
        # cube center expressed in the grasp frame
        side = {None: 0.0, "index": -1.0, "middle": 1.0}[self.limp]
        off = np.array([-0.002, -0.007, 0.016 * side])
        if variant == 1:
            off += [0.006, 0.008, 0.0]
        elif variant == 2:
            off += [-0.006, -0.002, 0.004 * side]
        return off

    def plan_grasp(self, blocks, name, variant):
        c = np.array(blocks[name]["pos"])
        yaw = blocks[name]["yaw"]
        off = self.cube_offset(variant)
        openq = np.array([0, 0.25, 0, 0, 0, 0, 0.0])
        cands = []
        for k in range(4):
            for skew in (0.0, 0.22, -0.22):
                ang = yaw + k * np.pi / 2 + skew
                ang = np.arctan2(np.sin(ang), np.cos(ang))
                for tilt in (0.0, 0.25, -0.25, 0.55):
                    pref = 0.5 * abs(np.arctan2(np.sin(ang - 0.1), np.cos(ang - 0.1))) + 1.0 * abs(tilt) \
                        + 2.5 * abs(skew)
                    cands.append((pref, ang, tilt))
        cands.sort()
        best = None
        tried = 0
        for pref, ang, tilt in cands:
            if best is not None and (pref >= best[0] or tried > 40):
                break
            tried += 1
            R = self.grasp_R(ang, tilt)
            site = c - R @ off
            q, e = self.solve(site, R)
            if e > 4e-3:
                continue
            qp, ep = self.solve(site + [0, 0, 0.1], R, [q] + self.seeds())
            if ep > 4e-3:
                continue
            cost = pref + self.margin_cost(q) + self.margin_cost(qp) + 100 * (e + ep)
            cost += 2.0 * (self.collides(q, openq, blocks, 0.003, ignore=(name,)) > 0)
            for cl in (0.15, 0.28, 0.4):  # fingers sweep through while closing
                if self.collides(q, self.finger_q(cl), blocks, 0.004, ignore=(name,), skip=("table",)):
                    cost += 2.5
                    break
            cost += 0.3 * (self.collides(q, self.finger_q(0.3), blocks, 0.001, ignore=(name,)) > 0)
            cost += 2.0 * (self.collides(qp, openq, blocks, 0.004) > 0)
            cost += 2.0 * (self.collides(q, openq, {name: blocks[name]}, 0.0) > 0
                           and abs(tilt) > 0.4)
            qm, em = self.ik(site + [0, 0, 0.05], R, q)
            cost += 2.0 * (self.ik(site + [0, 0, 0.1], R, qm)[1] > 5e-3)
            cost += 2.0 * (em > 5e-3 or np.abs(qm - q).max() > 0.8)
            if best is None or cost < best[0]:
                best = (cost, site, R, qp, q, ang, tilt)
        return best

    # ------------------------------------------------------------ probing
    def probe_points(self, blocks):
        tgt = np.array(blocks[self.task["target"]]["pos"][:2])
        bins = [np.array(v) for v in self.r.bin_xy.values()]
        out = []
        for x in np.arange(0.20, 0.35, 0.025):
            for y in np.arange(-0.42, -0.02, 0.025):
                p = np.array([x, y])
                cl = min(np.linalg.norm(p - np.array(b["pos"][:2])) for b in blocks.values())
                bc = min(np.abs(p - b).max() for b in bins)
                if bc < 0.09:
                    continue
                score = min(cl, 0.085) * 8 - np.linalg.norm(p - [0.25, -0.25]) - 0.3 * np.linalg.norm(p - tgt)
                out.append((score, x, y))
        out.sort(reverse=True)
        return [np.array([x, y]) for _, x, y in out]

    def lowest_offset(self, q):
        """offset of the lowest hand point from the grasp site."""
        p, _ = self.fk(q)
        best = None
        for g, v in self.geoms:
            w = v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
            i = np.argmin(w[:, 2])
            if best is None or w[i, 2] < best[2]:
                best = w[i]
        return best - p

    def probe_pose(self, blocks):
        openq = np.array([0, 0.25, 0, 0, 0, 0, 0.0])
        home = self.true_q(self.r.home_arm)
        fallback = None
        tried = 0
        for pt in self.probe_points(blocks):
            tried += 1
            if tried > 40:
                break
            for ang in (-0.2, 0.3, -0.7):
                R = self.grasp_R(ang, 0.0)
                q, e = self.solve(np.array([pt[0] + 0.05, pt[1], self.table + 0.11]), R)
                off = self.lowest_offset(q)
                xy = pt - off[:2]
                top = np.array([xy[0], xy[1], self.table + 0.064 - off[2]])
                q_top, e = self.solve(top, R, [q] + self.seeds())
                q_hi, e2 = self.solve(top + [0, 0, 0.07], R, [q_top] + self.seeds())
                if fallback is None:
                    fallback = (q_top, q_hi, top, R)
                if max(e, e2) > 3e-3 or self.margin_cost(q_top) > 0.1:
                    continue
                ok = self.path_clear(home, q_hi, openq, blocks, 0.01)
                qp = q_top
                for dz in (-0.03, -0.064, -0.115):
                    if not ok:
                        break
                    qn, en = self.ik(top + [0, 0, dz], R, qp, 40)
                    deep = dz < -0.1
                    ok = en < (1.2e-2 if deep else 5e-3) and \
                        (deep or self.collides(qn, openq, blocks, 0.008, skip=("table",)) == 0)
                    qp = qn
                if ok:
                    return q_top, q_hi, top, R
        print("no clean probe pose")
        return fallback

    def estimate_bias(self, q, hq):
        """shoulder offset that puts the lowest hand point on the table."""
        bs = np.linspace(-0.22, 0.22, 89)
        errs = []
        for b in bs:
            qt = np.array(q, float)
            qt[0] += b
            errs.append(abs(self.lowest(qt, hq) - self.table))
        return float(bs[int(np.argmin(errs))])

    def probe(self):
        """Touch the table to measure the shoulder pitch sensor error."""
        o = self.obs
        blocks0 = {k: np.array(v["pos"]) for k, v in o["blocks"].items()}
        q_top, q_hi, top, R = self.probe_pose(o["blocks"])

        # first transit, combined with a finger check and a latency check
        start = self.true_q(self.cmd)
        n = max(2, int(np.ceil(1.5 * np.abs(q_hi - start).max() / (1.2 * DT))))
        n = max(n, 20)
        first_change = None
        held = 0
        checked = False
        a0 = np.array(o["arm_target"])
        i = 0
        while i < n or not checked:
            i += 1
            self.set_true(start + (q_hi - start) * smooth(min(1.0, i / n)))
            if not checked:
                self.ccmd = 0.3
            o = yield from self.step()
            if first_change is None and np.abs(o["arm_target"] - a0).max() > 1e-5:
                first_change = i
                self.delayed = i > 4
            if not checked and abs(o["closure"] - 0.3) < 0.01:
                held += 1
                if held >= 7:
                    h = o["qpos"][7:]
                    dev_i = np.abs(h[3:5] - [0.9, 0.24])
                    dev_m = np.abs(h[5:7] - [0.9, 0.24])
                    if dev_i.max() > 0.2 and dev_i.max() > dev_m.max() + 0.15:
                        self.limp = "index"
                    elif dev_m.max() > 0.2 and dev_m.max() > dev_i.max() + 0.15:
                        self.limp = "middle"
                    checked = True
                    self.ccmd = 0.0
            if i > 100:
                checked = True
                self.ccmd = 0.0
        yield from self.move_line(top, R, 0.2)
        yield from self.settle(3)
        print("delayed", self.delayed, "limp", self.limp)

        speed = 0.032 if self.delayed else 0.04
        lag = 0.04
        base = []
        for _ in range(3):
            o = yield from self.step()
            base.append(o["arm_target"] - o["qpos"][:7] - lag * o["qvel"][:7])
        base0 = np.mean(base, axis=0)
        hist = []
        q = self.true_q(self.cmd)
        z = top[2]
        over = 0
        moving = 0
        contact_q = None
        t0 = self.obs["t"]
        a_prev = np.array(self.cmd)
        while z > top[2] - 0.125 and self.obs["t"] - t0 < 7.0:
            z -= speed * DT
            q, _ = self.ik(np.array([top[0], top[1], z]), R, q, 20)
            self.set_true(q)
            o = yield from self.step()
            res = o["arm_target"] - o["qpos"][:7] - lag * o["qvel"][:7]
            if np.abs(o["arm_target"] - a_prev).max() > 1e-4:
                moving += 1
            a_prev = np.array(o["arm_target"])
            if moving < 2:
                continue
            if len(hist) < 12:
                hist.append(res)
                if len(hist) == 12:
                    h = np.array(hist[3:])
                    base1 = h.mean(axis=0)
                    thr = max(0.0035, 5 * h.std(axis=0).max())
                continue
            dev = np.abs(res - base1).max()
            over = over + 1 if dev > thr else 0
            if over >= 2:
                est = self.estimate_bias(o["qpos"][:7], o["qpos"][7:])
                near = min((0.0, BIAS8, -BIAS8), key=lambda b: abs(b - est))
                if abs(est - near) < 0.045:
                    contact_q = np.array(o["qpos"][:7])
                    newb = near
                    break
                # does not fit any known fault: disturbance, keep descending
                print("implausible contact, est", est)
                thr *= 1.4
                over = 0
        self.probed_ok = contact_q is not None
        if contact_q is None:
            newb = 0.0
        print("probe contact", contact_q is not None, "bias", newb, "t", self.obs["t"])
        # stop, then lift straight up
        self.cmd = np.array(self.obs["arm_target"])
        self.bias = newb
        p, Rc = self.cmd_pose()
        yield from self.move_line(p + [0, 0, 0.1], R, 0.2)
        for k, v in self.obs["blocks"].items():
            if np.linalg.norm(np.array(v["pos"]) - blocks0[k]) > 0.01:
                print("probe moved", k)

    # ------------------------------------------------------------ main script
    def blocks_now(self):
        return {k: dict(v) for k, v in self.obs["blocks"].items()}

    def done_check(self):
        b = self.obs["blocks"]
        a = np.array(b[self.task["target"]]["pos"])
        c = np.array(b[self.task["destination"]]["pos"])
        return np.linalg.norm(a[:2] - c[:2]) < 0.017 and abs(a[2] - c[2] - 2 * self.h) < 0.008

    def script(self):
        yield from self.probe()
        variant = 0
        attempt = 0
        fails = 0
        while True:
            if self.done_check() and self.ccmd < 0.05:
                yield from self.step()
                continue
            ok = yield from self.pick(variant)
            if not ok:
                attempt += 1
                fails += 1
                variant = attempt % 3
                if fails >= 2 and not self.probed_ok:
                    # the probe was inconclusive: try another sensor hypothesis
                    self.bias = {0.0: BIAS8, BIAS8: -BIAS8, -BIAS8: 0.0}[self.bias]
                    fails = 0
                continue
            fails = 0
            yield from self.place()
            attempt += 1

    def pick(self, variant):
        name = self.task["target"]
        if self.ccmd > 0.01:
            yield from self.set_closure(0.0, 0.3)
        blocks = self.blocks_now()
        plan = self.plan_grasp(blocks, name, variant)
        if plan is None:
            print("no grasp plan")
            yield from self.step()
            return False
        _, site, R, qp, qg, ang, tilt = plan
        print("grasp ang %.2f tilt %.2f cost %.2f t %.2f" % (ang, tilt, plan[0], self.obs["t"]))
        p, Rc = self.cmd_pose()
        above = site + [0, 0, 0.1]
        # travel high enough to clear the cubes
        zt = max(above[2], self.table + 0.17)
        if p[2] < zt - 0.02 and np.linalg.norm((p - above)[:2]) > 0.05:
            yield from self.move_line(np.array([p[0], p[1], zt]), Rc, 0.25)
        qa, ea = self.solve(above, R, [qp] + self.seeds())
        if ea < 3e-3 and self.path_clear(self.true_q(self.cmd), qa, np.array([0, 0.25, 0, 0, 0, 0, 0.0]), blocks):
            yield from self.move_joints(qa, 1.3)
        else:
            yield from self.move_line(above, R, 0.3, 2.0)
            if np.linalg.norm(self.cmd_pose()[0] - above) > 0.012:
                yield from self.move_joints(qa, 1.0)
        yield from self.settle(2)
        # refresh cube position, then descend
        c = np.array(self.obs["blocks"][name]["pos"])
        site = c - R @ self.cube_offset(variant)
        yield from self.move_line(site + [0, 0, 0.04], R, 0.15)
        yield from self.move_line(site, R, 0.08)
        yield from self.settle(2)
        c = np.array(self.obs["blocks"][name]["pos"])
        site2 = c - R @ self.cube_offset(variant)
        if np.linalg.norm(site2 - site) > 0.004:
            yield from self.move_line(site2, R, 0.05)
            site = site2
        yield from self.set_closure(0.45, 0.25)
        yield from self.set_closure(1.0, 0.4)
        yield from self.settle(3, 1.2)
        zlift = max(site[2] + 0.085, self.table + 0.135)
        yield from self.move_line(np.array([site[0], site[1], zlift]), R, 0.15)
        yield from self.settle(2)
        c = np.array(self.obs["blocks"][name]["pos"])
        p, _ = self.meas_pose()
        if c[2] < self.table + self.h + 0.045 or np.linalg.norm(c - p) > 0.07:
            print("grasp failed", c, p)
            yield from self.set_closure(0.0, 0.4)
            yield from self.settle(2)
            p, Rc = self.cmd_pose()
            yield from self.move_line(np.array([p[0], p[1], max(p[2], self.table + 0.16)]), Rc, 0.2)
            return False
        return True

    def held(self):
        name = self.task["target"]
        c = np.array(self.obs["blocks"][name]["pos"])
        p, _ = self.meas_pose()
        return np.linalg.norm(c - p) < 0.07 and c[2] > self.table + self.h + 0.008

    def plan_place(self):
        """Return (R, offset of cube from site in world) for placing."""
        o = self.obs
        name, dest = self.task["target"], self.task["destination"]
        c = np.array(o["blocks"][name]["pos"])
        d = np.array(o["blocks"][dest]["pos"])
        p, R = self.meas_pose()
        rel = R.T @ (c - p)
        dyaw = o["blocks"][dest]["yaw"] - o["blocks"][name]["yaw"]
        blocks = self.blocks_now()
        q0 = self.true_q(self.cmd)
        best = None
        cur = np.arctan2(R[1, 0], R[0, 0])
        for k in range(-4, 5):
            a = dyaw + k * np.pi / 2
            if abs(a) > 1.5 * np.pi:
                continue
            Rn = rotz(a) @ R
            ang = cur + a
            ang = np.arctan2(np.sin(ang), np.cos(ang))
            site = d + [0, 0, 2 * self.h] - Rn @ rel
            q, e = self.solve(site, Rn, [q0] + self.seeds()[1:])
            if e > 5e-3:
                continue
            qh, eh = self.solve(site + [0, 0, 0.05], Rn, [q] + self.seeds())
            if eh > 5e-3:
                continue
            cost = 0.4 * abs(np.arctan2(np.sin(ang - 0.1), np.cos(ang - 0.1))) + 0.15 * abs(a)
            cost += self.margin_cost(q) + self.margin_cost(qh) + 0.2 * np.abs(q - q0).max()
            cost += 3.0 * (self.collides(q, o["qpos"][7:], blocks, 0.002, ignore=(name,)) > 0)
            cost += 2.0 * (self.collides(qh, o["qpos"][7:], blocks, 0.004, ignore=(name,)) > 0)
            for cl in (0.15, 0.28, 0.4):  # fingers sweep through while opening
                if self.collides(q, self.finger_q(cl), blocks, 0.004, ignore=(name, dest)):
                    cost += 2.0
                    break
            cost += 2.0 * (np.abs(qh - q).max() > 0.8)
            # the straight carry path must not run into the body
            if best is None or cost < best[0]:
                p0, R0 = self.cmd_pose()
                rv = rotvec(Rn @ R0.T)
                end = site + [0, 0, 0.05]
                end[2] = max(end[2], p0[2])
                qw = q0
                for s in (0.2, 0.4, 0.6, 0.8, 1.0):
                    qw, ew = self.ik(p0 + (end - p0) * s, expmap(rv * s) @ R0, qw, 30)
                    if ew > 0.01 or self.collides(qw, o["qpos"][7:], blocks, 0.008, ignore=(name,)):
                        cost += 3.0
                        break
            if best is None or cost < best[0]:
                best = (cost, Rn)
        if best is None:
            print("no place plan")
            return R
        return best[1]

    def place(self):
        name, dest = self.task["target"], self.task["destination"]
        R = self.plan_place()

        def goal(h):
            c = np.array(self.obs["blocks"][name]["pos"])
            d = np.array(self.obs["blocks"][dest]["pos"])
            want = d + [0, 0, 2 * self.h + h]
            return want, c

        # transit above the destination
        p, Rm = self.meas_pose()
        rel = Rm.T @ (np.array(self.obs["blocks"][name]["pos"]) - p)
        want, _ = goal(0.045)
        site = want - R @ rel
        pc, Rc = self.cmd_pose()
        site_hi = np.array([site[0], site[1], max(site[2], pc[2])])
        yield from self.move_line(site_hi, R, 0.25, 1.8)
        yield from self.move_line(site, R, 0.15)

        # closed-loop alignment using the true cube pose
        for h, tol, speed in ((0.035, 0.005, 0.1), (0.008, 0.004, 0.06)):
            want, _ = goal(h)
            yield from self.move_line(site + [0, 0, want[2] - self.obs["blocks"][name]["pos"][2]], R, speed)
            site = self.cmd_pose()[0]
            for it in range(3):
                yield from self.settle(2)
                if not self.held():
                    print("lost cube")
                    return
                if h > 0.02 and it < 2:
                    # level the held cube (rotate the hand about the cube center)
                    w, x, y, z = self.obs["blocks"][name]["quat"]
                    Rc = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                                   [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                                   [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
                    k = int(np.argmax(np.abs(Rc[2])))
                    u = Rc[:, k] * np.sign(Rc[2, k])
                    ax = np.cross(u, [0, 0, 1.0])
                    s = np.linalg.norm(ax)
                    ang = np.arcsin(min(1.0, s))
                    if ang > 0.06:
                        pm, Rm = self.meas_pose()
                        c = np.array(self.obs["blocks"][name]["pos"])
                        relc = Rm.T @ (c - pm)
                        Rn = expmap(ax / s * min(ang, 0.6)) @ R
                        sn = c - Rn @ relc
                        qn, en = self.ik(sn, Rn, self.true_q(self.cmd))
                        if en < 4e-3:
                            print("level cube by %.2f" % ang)
                            R, site = Rn, sn
                            yield from self.move_line(site, R, 0.08, 0.8)
                            continue
                want, c = goal(h)
                err = want - c
                if np.linalg.norm(err[:2]) < tol and abs(err[2]) < 0.006:
                    break
                n = np.linalg.norm(err)
                if n > 0.06:
                    err *= 0.06 / n
                site = site + err
                yield from self.move_line(site, R, 0.08)
        want, c = goal(-0.0015)
        err = want - c
        site = site + np.clip(err, -0.02, 0.02)
        yield from self.move_line(site, R, 0.04)
        yield from self.settle(3)
        print("release t %.2f err" % self.obs["t"], np.round(goal(0)[0] - goal(0)[1], 4))
        if self.REL == "snap":
            self.ccmd = 0.0
            yield from self.step()
            yield from self.settle(3)
        else:
            yield from self.set_closure(0.5, 0.25)
        yield from self.settle(2)
        # move the curled fingers off the cube face while they uncurl
        xh = R[:, 0] * np.array([1, 1, 0])
        xh /= np.linalg.norm(xh)
        p0 = self.cmd_pose()[0]
        q = self.true_q(self.cmd)
        c0 = self.ccmd
        for i in range(1, 16):
            self.ccmd = c0 * (1 - i / 15)
            rise = np.array([0, 0, self.LIFT * min(1, i / 9)])
            q, _ = self.ik(p0 + xh * self.SHIFT * min(1, i / 7) + rise, R, q, 20)
            self.set_true(q)
            yield from self.step()
        yield from self.settle(3)
        p = self.cmd_pose()[0]
        yield from self.move_line(p + [0, 0, 0.035], R, 0.08)
        yield from self.move_line(p + [0, 0, 0.09], R, 0.2)
        for _ in range(18):
            yield from self.step()

    def act(self, obs):
        self.obs = obs
        if self.gen is None:
            self.cmd = np.array(obs["arm_target"], float)
            self.handq = np.array(obs["qpos"][7:], float)
            self.gen = self.script()
            return next(self.gen)
        return self.gen.send(obs)
