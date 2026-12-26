"""Stack one cube on another with a G1 right arm + Dex3 hand, tolerant to common faults.

Sequence: (1) move over a free patch of table, test which fingers follow commands, then lower
the hand until it touches the table to find a shoulder-pitch sensor offset; (2) top-down grasp
with IK that keeps the arm clear of the torso; (3) place with feedback on the cube pose; retry.
"""
import numpy as np
import mujoco

TABLE = 0.78
H = 0.025
DT = 0.04
COLORS = ("red", "green", "blue")
REST = np.array([0.0, -0.8, 0.1, 0.1, -0.8, -0.1, -0.3])
REST2 = np.array([0.1, -0.3, -0.5, 0.2, -1.3, -0.7, 0.0])


def rot_heading(psi, tilt=0.0):
    """Palm-down hand frame: x = finger direction (heading psi), y = out of palm (down)."""
    x = np.array([np.cos(psi) * np.cos(tilt), np.sin(psi) * np.cos(tilt), -np.sin(tilt)])
    z = np.array([-np.sin(psi), np.cos(psi), 0.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def rot_exp(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def orient(psi, tilt=0.0, roll=0.0):
    return rot_heading(psi, tilt) @ rot_exp(np.array([roll, 0.0, 0.0]))


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class Kin:
    def __init__(self, robot):
        self.m = m = robot.model
        self.d = mujoco.MjData(m)
        self.site = m.site(robot.grasp_site).id
        self.qadr = np.array(robot.arm_qpos_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.dofs = np.array(robot.arm_dof_adr)
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)

        def geoms(pred):
            return [g for g in range(m.ngeom) if pred(m.body(m.geom_bodyid[g]).name)
                    and (m.geom_contype[g] or m.geom_conaffinity[g])]

        self.verts = []
        for g in geoms(lambda n: n.startswith("right_hand") or n.startswith("right_wrist")):
            t = m.geom_type[g]
            if t == mujoco.mjtGeom.mjGEOM_MESH:
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]].copy()
            else:
                s = m.geom_size[g]
                if t == mujoco.mjtGeom.mjGEOM_BOX:
                    ext = s
                elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                    ext = np.array([s[0]] * 3)
                else:
                    ext = np.array([s[0], s[0], s[1] + s[0]])
                v = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * ext
            self.verts.append((g, np.asarray(v, float)))
        self.torso = geoms(lambda n: n in ("torso_link", "pelvis", "waist_roll_link", "waist_yaw_link"))
        self.arm_geoms = geoms(lambda n: n in ("right_elbow_link", "right_wrist_roll_link",
                                               "right_wrist_pitch_link", "right_wrist_yaw_link",
                                               "right_shoulder_yaw_link"))

    def fk(self, q, hand=None):
        d = self.d
        d.qpos[self.qadr] = q
        if hand is not None:
            d.qpos[self.hadr] = hand
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    def lowest(self, q, hand):
        """Height of the lowest point of the wrist and hand."""
        self.fk(q, hand)
        best = 10.0
        for g, v in self.verts:
            R = self.d.geom_xmat[g].reshape(3, 3)
            best = min(best, self.d.geom_xpos[g][2] + (v @ R[2]).min())
        return best

    def clearance(self, q):
        """Smallest distance between the arm and the torso."""
        self.fk(q)
        best = 0.1
        for a in self.arm_geoms:
            for b in self.torso:
                best = min(best, mujoco.mj_geomDistance(self.m, self.d, a, b, 0.1, None))
        return best

    def ik(self, pos, R, q0, iters=60, rest=None):
        q = np.clip(np.array(q0, float), self.lo, self.hi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = rotvec(R @ Rc.T)
            small = np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3
            if small and rest is None:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, self.dofs], 0.3 * jr[:, self.dofs]])
            e = np.concatenate([ep, 0.3 * er])
            lam = 1e-4 + 0.05 * min(1.0, float(e @ e) * 20)
            dq = np.linalg.solve(J.T @ J + lam * np.eye(7), J.T @ e)
            if rest is not None:
                N = np.eye(7) - np.linalg.pinv(J, rcond=1e-2) @ J
                pull = N @ (0.08 * (rest - q))
                if small and np.abs(pull).max() < 2e-3:
                    break
                dq += pull
            n = np.abs(dq).max()
            if n > 0.3:
                dq *= 0.3 / n
            q = np.clip(q + dq, self.lo, self.hi)
        p, Rc = self.fk(q)
        err = np.linalg.norm(pos - p) + 0.1 * np.linalg.norm(rotvec(R @ Rc.T))
        return q, err

    def solve(self, pos, R, seed):
        """Best collision-free IK over a few starting postures; (q, pose error, cost)."""
        best = None
        for start, rest in ((seed, REST), (REST, REST), (REST2, REST2), (seed, None)):
            q, err = self.ik(pos, R, start, iters=150, rest=rest)
            clear = self.clearance(q)
            cost = 100 * err + 60 * max(0.0, 0.012 - clear) + 0.04 * np.linalg.norm(q - seed)
            if best is None or cost < best[2]:
                best = (q, err, cost)
            if err < 0.003 and clear > 0.012:
                break
        return best


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.kin = Kin(robot)
        self.target = task["target"]
        self.dest = task["destination"]
        self.bias = np.zeros(7)      # sensor reading minus true joint angle
        self.integ = np.zeros(7)     # command compensation for sag / weak joints
        self.q_des = None            # desired true joint angles
        self.cmd = None
        self.clo = 0.0
        self.obs = None
        self.gen = None
        self.limp = {"index": False, "middle": False, "thumb": False}
        self.n_steps = 0
        self.first_target = None
        self.latency = None          # control steps between sending and execution

    def act(self, obs):
        self.obs = obs
        if self.gen is None:
            self.q_des = np.array(obs["arm_target"], float)
            self.first_target = self.q_des.copy()
            self.cmd = self.q_des.copy()
            self.gen = self._run()
        elif self.latency is None and np.abs(obs["arm_target"] - self.first_target).max() > 2e-3:
            self.latency = self.n_steps - 1
        self.n_steps += 1
        return next(self.gen)

    # basic ------------------------------------------------------------------------------------
    def q_true(self):
        return np.array(self.obs["qpos"][:7]) - self.bias

    def hand_q(self):
        return np.array(self.obs["qpos"][7:14])

    def cube(self, color):
        return np.array(self.obs["blocks"][color]["pos"])

    def pose_meas(self):
        return self.kin.fk(self.q_true(), self.hand_q())

    def step(self):
        self.cmd = np.clip(self.q_des + self.bias + self.integ, self.r.arm_lower, self.r.arm_upper)
        yield np.r_[self.cmd, self.clo]

    def caught_up(self, tol=2e-3):
        return np.abs(self.obs["arm_target"] - self.cmd).max() < tol

    def wait(self, seconds):
        for _ in range(int(round(seconds / DT))):
            yield from self.step()

    def settle(self, max_s=1.2, integrate=True, extra=2):
        """Wait until the last command has been executed and the arm is still."""
        quiet = 0
        since = 2
        for i in range(int(max_s / DT)):
            yield from self.step()
            since += 1
            still = np.abs(self.obs["qvel"][:7]).max() < 0.1
            if self.caught_up() and still:
                quiet += 1
            else:
                quiet = 0
            # integrate only on a reading that already reflects the previous correction
            if integrate and still and since >= 3 and self.caught_up(3e-4):
                err = self.q_des - self.q_true()
                if np.abs(err).max() < (0.0035 if (self.latency or 0) > 3 else 0.001):
                    err = 0 * err  # close enough; with late commands each change costs time
                self.integ = np.clip(self.integ + 0.35 * np.clip(err, -0.05, 0.05), -0.12, 0.12)
                since = 0
            if quiet >= extra + (2 if integrate else 0):
                return

    def move(self, pos, R, speed=0.25, stop=None):
        """Straight-line Cartesian move of the grasp site from the current desired pose."""
        p0, R0 = self.kin.fk(self.q_des)
        rv = rotvec(R @ R0.T)
        dist = np.linalg.norm(pos - p0)
        ang = np.linalg.norm(rv)
        qg, _, _ = self.kin.solve(pos, R, self.q_des)
        qs = self.q_des.copy()
        dur = max(dist / speed, ang / 2.0, np.abs(qg - self.q_des).max() / 1.3, 0.12)
        n = int(np.ceil(dur * 1.15 / DT))
        a = 0.15
        for i in range(1, n + 1):
            s = i / n
            if s < a:
                u = s * s / (2 * a * (1 - a))
            elif s > 1 - a:
                u = 1 - (1 - s) ** 2 / (2 * a * (1 - a))
            else:
                u = (s - a / 2) / (1 - a)
            p = p0 + u * (pos - p0)
            Ri = rot_exp(u * rv) @ R0
            q, _ = self.kin.ik(p, Ri, self.q_des, iters=10, rest=qs + u * (qg - qs))
            self.q_des = self.q_des + np.clip(q - self.q_des, -0.075, 0.075)
            yield from self.step()
            if stop is not None and stop():
                return True
        q, err = self.kin.ik(pos, R, self.q_des, iters=60)
        if err > 0.005:
            q = qg
        while np.abs(q - self.q_des).max() > 1e-3:
            self.q_des = self.q_des + np.clip(q - self.q_des, -0.06, 0.06)
            yield from self.step()
        return False

    def move_joints(self, qg, speed=1.0):
        qs = self.q_des.copy()
        n = max(int(np.ceil(1.5 * np.abs(qg - qs).max() / speed / DT)), 3)
        for i in range(1, n + 1):
            u = i / n
            u = u * u * (3 - 2 * u)
            self.q_des = self.q_des + np.clip(qs + u * (qg - qs) - self.q_des, -0.075, 0.075)
            yield from self.step()

    # diagnosis and calibration -----------------------------------------------------------------
    def check_fingers(self):
        h = self.hand_q()
        c = float(self.obs["closure"])
        f = min(c / 0.5, 1.0)
        t = max(c - 0.5, 0.0) / 0.5
        for name, i in (("index", 3), ("middle", 5)):
            if abs(h[i] - 1.5 * f) > 0.45 or abs(h[i + 1] - 0.4 * f) > 0.3:
                self.limp[name] = True
        if np.abs(h[1:3] - np.array([0.25 - 0.75 * t, -0.4 * t])).max() > 0.35:
            self.limp["thumb"] = True
        print("fingers: closure %.2f hand %s limp %s" % (c, np.round(h, 2), [k for k, v in self.limp.items() if v]))

    def pick_touch_spot(self, R, avoid=()):
        """A free patch of table (well away from its near edge, the cubes and the bins)."""
        cubes = [self.cube(c)[:2] for c in COLORS]
        tgt = self.cube(self.target)[:2]
        home = self.kin.fk(self.q_des)[0][:2]
        h = R[:2, 0] / np.linalg.norm(R[:2, 0])
        options = []
        for x in np.arange(0.23, 0.305, 0.01):
            for y in np.arange(-0.42, -0.07, 0.02):
                p = np.array([x, y])
                # a shoulder-pitch error shifts the hand in x (and z) but not in y
                clear = 1.0
                for c in cubes:
                    for off in (-0.045, -0.02, 0.03):
                        dx, dy = c - (p + off * h)
                        clear = min(clear, np.hypot(max(0.0, abs(dx) - 0.035), dy))
                cost = np.linalg.norm(p - tgt) + 0.3 * np.linalg.norm(p - home)
                cost += 30 * max(0.0, 0.07 - clear) + 1.0 * max(0.0, 0.25 - x)
                cost += sum(5.0 for a in avoid if np.linalg.norm(p - a) < 0.08)
                options.append((cost, x, y, clear))
        options.sort()
        first = None
        tried = []
        for cost, x, y, clear in options:
            if any(np.hypot(x - a, y - b) < 0.035 for a, b in tried):
                continue  # next to a spot already found unreachable
            hover = np.array([x, y, 0.875])
            q, err, _ = self.kin.solve(hover + [0, 0, 0.04], R, self.q_des)
            _, err2, _ = self.kin.solve(hover + [0, 0, -0.08], R, q)
            found = (hover, q, clear)
            first = first or found
            if err < 0.004 and err2 < 0.006 and self.kin.clearance(q) > 0.012:
                break
            tried.append((x, y))
            if len(tried) >= 14:
                found = first
                break
        hover, q, clear = found
        print("touch spot", np.round(hover[:2], 2), "clear %.3f" % clear)
        return hover, q

    def calibrate(self):
        R = orient(0.5, 0.0, -0.25)
        self.clo = 0.7
        t0 = self.obs["t"]
        hover, qg = self.pick_touch_spot(R)
        yield from self.move_joints(qg, speed=1.1)
        yield from self.move(hover, R, speed=0.2)
        # make sure the closing command has had time to act
        seen = 0
        while self.obs["t"] - t0 < 2.5:
            seen = seen + 1 if self.obs["closure"] > 0.69 else 0
            if seen >= 10:
                break
            yield from self.step()
        self.check_fingers()
        self.clo = 0.0
        for _ in range(60):
            yield from self.step()
            if self.obs["closure"] < 0.02 and np.abs(self.obs["qvel"][7:14]).max() < 0.5 and self.caught_up():
                break
        yield from self.settle(0.8, integrate=False)
        self.check_fingers()
        d = yield from self.touch(hover, R)
        if d is None:
            # no contact or a spurious one (e.g. on a cube): try once more somewhere else
            pm, _ = self.kin.fk(self.q_des)
            yield from self.move(np.array([pm[0], pm[1], 0.91]), R, speed=0.2)
            spot, _ = self.pick_touch_spot(R, avoid=[hover[:2].copy()])
            yield from self.move(spot + [0, 0, 0.035], R, speed=0.3)
            yield from self.move(spot, R, speed=0.2)
            yield from self.settle(0.8, integrate=False)
            d = yield from self.touch(spot, R)
        if d is not None and abs(d) > np.radians(1.5):
            self.bias[0] += d
            self.q_des = self.q_true().copy()
        # lift straight up
        pm, _ = self.kin.fk(self.q_des)
        yield from self.move(np.array([pm[0], pm[1], 0.89]), R, speed=0.2)

    def touch(self, hover, R):
        """Lower the hand until it meets the table; return the shoulder offset or None."""
        before = [self.cube(c) for c in COLORS]

        def height_error():
            h = self.hand_q()
            zm = self.kin.lowest(self.q_true(), h)
            zt = self.kin.lowest(np.array(self.obs["arm_target"]) - self.bias, h)
            return zm - zt

        base = height_error()
        hist = []
        hit = 0
        contact = None
        p = hover.copy()
        rate = 0.0022 if (self.latency or 0) < 4 else 0.0016
        print("latency steps", self.latency)
        for i in range(int(0.16 / rate)):
            p[2] -= rate
            q, _ = self.kin.ik(p, R, self.q_des, iters=8)
            self.q_des = self.q_des + np.clip(q - self.q_des, -0.05, 0.05)
            yield from self.step()
            e = height_error()
            moving = np.abs(self.obs["arm_target"] - self.cmd).max() < 0.08
            if len(hist) >= 3:
                base = float(np.median(hist[-14:-3] if len(hist) > 8 else hist))
            if i > 6 and e - base > 0.0038:
                hit += 1
                if hit >= 2:
                    contact = (self.q_true().copy(), self.hand_q().copy())
                    break
            else:
                hit = 0
                if moving:
                    hist.append(e)
        if contact is None:
            print("calibration: no contact found")
            return None
        q, h = contact
        e0 = np.eye(7)[0]
        d = 0.0
        for _ in range(8):
            f = self.kin.lowest(q - d * e0, h) - (TABLE - 0.0008)
            g = (self.kin.lowest(q - (d + 0.01) * e0, h) - (TABLE - 0.0008) - f) / 0.01
            if abs(g) < 0.02:
                break
            d = float(np.clip(d - f / g, -0.3, 0.3))
        moved = max(np.linalg.norm(self.cube(c) - b) for c, b in zip(COLORS, before))
        print("calibration: contact at t=%.2f, shoulder offset %.2f deg, cube motion %.3f" % (
            self.obs["t"], np.degrees(d), moved))
        self.q_des = self.q_true().copy()
        if moved > 0.008 or abs(d) > np.radians(11.0):
            return None
        return d

    # grasping ----------------------------------------------------------------------------------
    def cube_offset(self, attempt=0):
        """Desired cube centre in the hand frame at grasp (varied between retries)."""
        dz = -0.006
        if self.limp["index"]:
            dz = -0.012
        if self.limp["middle"]:
            dz = 0.012
        dx, dy = [(0.004, -0.004), (-0.001, 0.008), (-0.003, -0.006)][attempt % 3]
        return np.array([dx, dy, dz])

    def plan_grasp(self, attempt):
        cube = self.cube(self.target)
        yaw = self.obs["blocks"][self.target]["yaw"]
        others = [self.cube(c) for c in COLORS if c != self.target]
        off = self.cube_offset(attempt)
        options = []
        for k in range(4):
            psi = (yaw + k * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
            if not -1.3 < psi < 2.0:
                continue
            for tilt, roll, pen in ((0.0, 0.5, 0.0), (0.0, 0.3, 0.15), (0.2, 0.4, 0.4)):
                R = orient(psi, tilt, roll)
                pos = cube - R @ off
                q, err, c1 = self.kin.solve(pos, R, self.q_des)
                _, _, c2 = self.kin.solve(pos + [0, 0, 0.08], R, q)
                _, _, c3 = self.kin.solve(self.cube(self.dest) + [0, 0, 0.07], R, q)
                h = R[:, 0]
                cost = c1 + c2 + 0.3 * c3 + 0.3 * abs(psi - 0.45) + pen
                for o in others:
                    thumb = cube[:2] - 0.05 * h[:2]
                    cost += 40 * max(0.0, 0.065 - np.linalg.norm(o[:2] - thumb))
                    # the curling fingertips sweep down in front of the cube
                    front = min(np.linalg.norm(o[:2] - cube[:2] - s * h[:2]) for s in (0.045, 0.065, 0.085))
                    cost += 40 * max(0.0, 0.058 - front)
                margin = np.minimum(q - self.kin.lo, self.kin.hi - q).min()
                cost += max(0.0, 0.1 - margin)
                options.append((cost, len(options), psi, err, R, q))
        options.sort()
        i = 0
        if attempt in (2, 4):
            for j, o in enumerate(options[1:], 1):
                if abs(o[2] - options[0][2]) > 0.5 and o[3] < 0.008:
                    i = j
                    break
        return options[i]

    def grasp(self, attempt):
        _, _, psi, _, R, q_grasp = self.plan_grasp(attempt)
        off = self.cube_offset(attempt)
        cube = self.cube(self.target)
        pos = cube - R @ off
        self.clo = 0.0
        cur, _ = self.kin.fk(self.q_des)
        above = pos + [0, 0, 0.085]
        if np.linalg.norm(cur[:2] - pos[:2]) > 0.05:
            via = np.array([above[0], above[1], max(above[2], cur[2]) + 0.01])
            # Cartesian transit high above the cubes (a joint-space path can dip into them)
            yield from self.move(via, R, speed=0.35)
        yield from self.move(above, R, speed=0.25)
        yield from self.settle(1.0)
        cube = self.cube(self.target)
        pos = cube - R @ off
        yield from self.move(pos + [0, 0, 0.04], R, speed=0.15)
        start = self.cube(self.target).copy()
        moved = lambda: np.linalg.norm(self.cube(self.target) - start) > 0.02
        if (yield from self.move(pos, R, speed=0.1, stop=moved)):
            print("cube pushed during descent", np.round(self.cube(self.target) - start, 3))
            yield from self.retreat(R)
            return None
        yield from self.settle(1.0)
        pm, Rm = self.pose_meas()
        print("grasp t=%.2f psi=%.2f site err %s cube in hand %s" % (
            self.obs["t"], psi, np.round(pm - pos, 3), np.round(Rm.T @ (self.cube(self.target) - pm), 3)))
        for i in range(1, 19):
            self.clo = 0.92 * i / 18
            yield from self.step()
        for _ in range(30):
            if self.obs["closure"] > 0.91:
                break
            yield from self.step()
        yield from self.wait(0.24)
        p_now, _ = self.kin.fk(self.q_des)
        up = np.array([p_now[0], p_now[1], TABLE + 0.145])
        yield from self.move(up, R, speed=0.2)
        yield from self.settle(0.8)
        if self.cube(self.target)[2] < TABLE + H + 0.035:
            print("grasp failed t=%.2f cube %s" % (self.obs["t"], np.round(self.cube(self.target), 3)))
            yield from self.retreat(R)
            return None
        return R

    def retreat(self, R):
        self.clo = 0.0
        for _ in range(30):
            yield from self.step()
            if self.obs["closure"] < 0.05:
                break
        p, _ = self.kin.fk(self.q_des)
        yield from self.move(np.array([p[0], p[1], TABLE + 0.16]), R, speed=0.15)

    # placing -----------------------------------------------------------------------------------
    def holding(self):
        pm, _ = self.pose_meas()
        return np.linalg.norm(self.cube(self.target) - pm) < 0.09

    def place(self, R0):
        pm, Rm = self.pose_meas()
        dest = self.cube(self.dest)
        # keep the grasp orientation if reachable at the destination, otherwise turn
        best = None
        for dpsi in (0.0, -0.4, 0.4, -0.8, 0.8, -1.57, 1.57):
            R = rot_exp(np.array([0.0, 0.0, dpsi])) @ R0
            _, err, c1 = self.kin.solve(dest + [0, 0, 0.06], R, self.q_des)
            _, err2, c2 = self.kin.solve(dest + [0, 0, 0.13], R, self.q_des)
            cost = c1 + c2
            if best is None or cost < best[0] - 0.05:
                best = (cost, R)
            if max(err, err2) < 0.003 and cost < 0.4:
                break
        R = best[1]
        p_des, R_des = self.kin.fk(self.q_des)
        rel = Rm.T @ (self.cube(self.target) - pm)
        site = dest + [0, 0, 2 * H + 0.05] - R @ rel
        if p_des[2] < site[2] - 0.01:
            yield from self.move(np.array([p_des[0], p_des[1], site[2]]), R_des, speed=0.2)
        yield from self.move(site, R, speed=0.25)
        if not self.holding():
            print("lost cube in transit")
            yield from self.retreat(R)
            return False
        # feedback on the cube pose above the destination
        for it in range(4):
            if it:
                goal = self.cube(self.dest) + [0, 0, 2 * H + 0.015]
                err = goal - self.cube(self.target)
                if np.linalg.norm(err) < 0.007:
                    break
                p_now, _ = self.kin.fk(self.q_des)
                yield from self.move(p_now + np.clip(err, -0.08, 0.08), R, speed=0.12)
            yield from self.settle(0.8)
            if not self.holding():
                print("lost cube while aligning")
                yield from self.retreat(R)
                return False
        # touch down
        dstart = self.cube(self.dest)
        err = dstart + [0, 0, 2 * H - 0.004] - self.cube(self.target)
        p_now, _ = self.kin.fk(self.q_des)
        landed = lambda: (self.cube(self.target)[2] - self.cube(self.dest)[2] < 2 * H + 0.001
                          and np.linalg.norm(self.obs["blocks"][self.target]["linvel"]) < 0.02) or \
            np.linalg.norm(self.cube(self.dest) - dstart) > 0.008
        yield from self.move(p_now + err, R, speed=0.05, stop=landed)
        yield from self.settle(0.6, integrate=False)
        print("release t=%.2f cube-dest %s" % (self.obs["t"], np.round(self.cube(self.target) - self.cube(self.dest), 3)))
        # Open only part way (thumb off, fingers just clear of the face), lift, then open fully:
        # uncurling completely next to the cube tends to drag it off.
        for i in range(1, 11):
            self.clo = 0.92 - (0.92 - 0.35) * i / 10
            yield from self.step()
        yield from self.wait(0.24 + DT * (self.latency or 0))
        p_now, _ = self.kin.fk(self.q_des)
        yield from self.move(p_now + [0, 0, 0.07], R, speed=0.12)
        yield from self.settle(0.5, integrate=False)
        self.clo = 0.0
        yield from self.wait(0.3)
        p_now, _ = self.kin.fk(self.q_des)
        yield from self.move(p_now + [-0.03, -0.01, 0.04], R, speed=0.15)
        yield from self.settle(0.6, integrate=False)
        yield from self.wait(0.7)
        return True

    def stacked(self):
        rel = self.cube(self.target) - self.cube(self.dest)
        return abs(rel[0]) < 0.02 and abs(rel[1]) < 0.02 and abs(rel[2] - 2 * H) < 0.01

    def _run(self):
        yield from self.calibrate()
        attempt = 0
        while True:
            if not self.stacked():
                R = yield from self.grasp(attempt)
                if R is not None:
                    yield from self.place(R)
                attempt += 1
            else:
                # done: stay clear with the hand open
                self.clo = 0.0
                yield from self.step()
