
import numpy as np
import mujoco

Z = np.array([0.0, 0.0, 1.0])


def mat_from_quat(q):
    m = np.zeros(9)
    q = np.asarray(q, float)
    mujoco.mju_quat2Mat(m, q / np.linalg.norm(q))
    return m.reshape(3, 3)


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def rot_from_vec(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def grasp_rot(psi, roll):
    """Palm-down hand; fingers (pinch axis) heading psi, rolled about the pinch axis."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = -Z
    R = np.column_stack([x, y, np.cross(x, y)])
    return rot_from_vec(roll * x) @ R


def face_yaw(quat):
    """Heading of a horizontal face normal of a cube, modulo 90 deg."""
    R = mat_from_quat(quat)
    i = int(np.argmin(np.abs(R[2])))
    a = R[:, i]
    return float(np.arctan2(a[1], a[0])) % (np.pi / 2)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Controller:
    PSI_PREF = np.radians(12.0)
    GRASP_DZ = -0.005
    GRASP_DX = 0.0
    GRASP_DL = 0.0
    MIN_Z = 0.019
    SEEDS = (
        (0.2, 0.13, 0.64, -0.09, -1.8, 1.08, 0.01),
        (0.36, -1.37, -0.3, 0.53, -1.02, -1.4, -0.91),
        (-0.03, 0.16, 0.76, 0.13, -1.69, 1.56, 0.01),
    )

    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, robot.grasp_site)
        self.lo = np.asarray(robot.arm_lower, float)
        self.hi = np.asarray(robot.arm_upper, float)
        self.home = np.asarray(robot.home_arm, float)
        self.hi = self.hi.copy()
        self.hi[1] = 0.12  # larger shoulder roll presses the arm into the torso
        self.target = task["target"]
        self.dest = task["destination"]
        self.q_des = None
        self.integ = np.zeros(7)
        self.closure = 0.0
        self.gen = None
        self.filt = {}

    # ---------------------------------------------------------------- kinematics
    def fk(self, q):
        self.d.qpos[self.robot.arm_qpos_adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters, qref=None, knull=0.05):
        q = np.array(q0, float)
        qref = self.home if qref is None else qref
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            pc, Rc = self.fk(q)
            ep = p - pc
            er = rotvec(R @ Rc.T)
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < 3e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.robot.arm_dof_adr], 0.3 * jr[:, self.robot.arm_dof_adr]])
            e = np.r_[ep, 0.3 * er]
            Jp = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Jp @ e + (np.eye(7) - Jp @ J) @ (knull * (qref - q))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        return q

    def self_collision(self, q):
        """Penetration depth between the right arm and the rest of the robot."""
        self.d.qpos[self.robot.arm_qpos_adr] = q
        mujoco.mj_fwdPosition(self.m, self.d)
        depth = 0.0
        for k in range(self.d.ncon):
            c = self.d.contact[k]
            a = self.m.body(self.m.geom_bodyid[c.geom1]).name
            b = self.m.body(self.m.geom_bodyid[c.geom2]).name
            ra = a.startswith("right_") and ("shoulder" in a or "elbow" in a or "wrist" in a or "hand" in a)
            rb = b.startswith("right_") and ("shoulder" in b or "elbow" in b or "wrist" in b or "hand" in b)
            if ra != rb:
                other = b if ra else a
                if other.startswith("block"):
                    continue
                if other == "table":  # light table contact with the fingers is harmless
                    depth = max(depth, -0.008 - c.dist)
                else:
                    depth = max(depth, 0.002 - c.dist)
        return depth

    def solve(self, p, R, first=None):
        """Multi-seed IK. Returns (q, position error, orientation error)."""
        seeds = [self.home] + [np.array(s) for s in self.SEEDS]
        if first is not None:
            seeds.insert(0, first)
        wide = self.home.copy()
        wide[1] = -1.3
        best = None
        for qref in (self.home, wide):
            for s in seeds:
                q = self.ik(p, R, s, 90, qref=qref)
                pc, Rc = self.fk(q)
                ep = np.linalg.norm(p - pc)
                er = np.linalg.norm(rotvec(R @ Rc.T))
                score = ep + 0.1 * er
                if best is None or score < best[0]:
                    if ep < 0.02:
                        score += 10 * self.self_collision(q)
                if best is None or score < best[0]:
                    best = (score, q, ep, er)
                if best[0] < 0.006:
                    return best[1], best[2], best[3]
            seeds = seeds[:2]
        return best[1], best[2], best[3]

    def pose_cost(self, p, R, first=None):
        q, ep, er = self.solve(p, R, first)
        margin = np.min(np.minimum(q - self.lo, self.hi - q))
        cost = 100 * max(0, ep - 0.003) + 10 * max(0, er - 0.03) + 0.3 * max(0, 0.1 - margin) \
            + 300 * self.self_collision(q)
        return cost, q

    # ---------------------------------------------------------------- state
    def update(self, obs):
        self.obs = obs
        if self.q_des is None:
            self.d.qpos[:] = obs["kin"].qpos
            self.q_des = np.array(obs["arm_target"], float)
            self.p_cmd, self.R_cmd = self.fk(self.q_des)
        for name, b in obs["blocks"].items():
            pos = np.array(b["pos"], float)
            old = self.filt.get(name)
            if old is None or np.linalg.norm(pos - old) > 0.015:
                self.filt[name] = pos
            else:
                self.filt[name] = 0.5 * old + 0.5 * pos

    def pos(self, name):
        return self.filt[name]

    def site(self):
        return np.array(self.obs["grasp_site_pos"], float)

    def site_mat(self):
        return np.array(self.obs["grasp_site_mat"], float).reshape(3, 3)

    def action(self, solve=True):
        """Track (p_cmd, R_cmd) with IK plus integral correction of servo error."""
        if solve:
            q = self.ik(self.p_cmd, self.R_cmd, self.q_des, 8, qref=self.q_des)
            self.q_des = self.q_des + np.clip(q - self.q_des, -0.06, 0.06)
        qm = np.array(self.obs["qpos"][:7], float)
        err = self.q_des - qm
        err = np.where(np.abs(err) < 0.12, err, 0.0)  # only correct small (static) errors
        self.integ = np.clip(self.integ + 0.08 * err, -0.15, 0.15)
        cmd = np.clip(self.q_des + self.integ, self.lo, self.hi)
        return np.r_[cmd, np.clip(self.closure, 0.0, 1.0)]

    # ---------------------------------------------------------------- primitives
    def plan(self, p0, R0, p, R, speed, wspeed):
        """Straight Cartesian path whose arm posture blends toward a good IK solution
        of the goal; falls back to joint interpolation if that cannot be followed."""
        q0 = self.q_des.copy()
        w = rotvec(R @ R0.T)
        dist = np.linalg.norm(p - p0)
        q1 = None
        if dist < 0.16 and np.linalg.norm(w) < 0.3:
            # small moves (lifts, descents): stay on the current arm posture
            q1 = self.ik(p, R, q0, 60, qref=q0)
            pa, Ra = self.fk(q1)
            if np.linalg.norm(pa - p) > 0.008 or np.linalg.norm(rotvec(R @ Ra.T)) > 0.08:
                q1 = None
        if q1 is None:
            q1, _, _ = self.solve(p, R, first=q0)
        T = max(dist / speed, np.linalg.norm(w) / wspeed, np.max(np.abs(q1 - q0)) / 1.5, 0.04)
        n = int(np.ceil(1.25 * T / 0.04))

        def profile(i, n):
            s = i / n
            return 0.5 * s + 0.5 * s * s * (3 - 2 * s)

        path = []
        q = q0.copy()
        ok = True
        for i in range(1, n + 1):
            s = profile(i, n)
            pc = p0 + s * (p - p0)
            Rc = rot_from_vec(s * w) @ R0
            prev = q
            q = self.ik(pc, Rc, q, 12, qref=(1 - s) * q0 + s * q1, knull=0.15)
            pa, Ra = self.fk(q)
            if np.linalg.norm(pa - pc) > 0.025 or np.linalg.norm(rotvec(Rc @ Ra.T)) > 0.3 \
                    or np.max(np.abs(q - prev)) > 0.12 or (i % 4 == 0 and self.self_collision(q) > 0):
                ok = False
                break
            path.append((q, pc, Rc))
        if ok:
            return path
        print(f"joint-space transit at t={self.obs['t']:.2f}")
        n = int(np.ceil(1.25 * max(np.max(np.abs(q1 - q0)) / 1.3, dist / speed, 0.04) / 0.04))
        path = []
        for i in range(1, n + 1):
            s = profile(i, n)
            q = q0 + s * (q1 - q0)
            pa, Ra = self.fk(q)
            path.append((q, pa, Ra))
        return path

    def move(self, p, R=None, speed=0.25, wspeed=1.8, settle=0.0, tol=0.008):
        p0 = self.p_cmd.copy()
        R0 = self.R_cmd.copy()
        R = R0 if R is None else R
        p = np.array(p, float)
        path = self.plan(p0, R0, p, R, speed, wspeed)
        for q, pc, Rc in path:
            self.q_des, self.p_cmd, self.R_cmd = q, pc, Rc
            yield self.action(solve=False)
        self.p_cmd, self.R_cmd = p, R
        k = 0
        while k * 0.04 < settle and np.linalg.norm(self.site() - p) > tol:
            k += 1
            yield self.action()

    def wait(self, seconds):
        for _ in range(int(round(seconds / 0.04))):
            yield self.action()

    def ramp(self, c, seconds):
        c0 = self.closure
        n = max(1, int(round(seconds / 0.04)))
        for i in range(1, n + 1):
            self.closure = c0 + (c - c0) * i / n
            yield self.action()

    # ---------------------------------------------------------------- planning
    def choose_grasp(self, attempt):
        """Pick hand heading (a cube face normal) and roll about the pinch axis."""
        c = self.pos(self.target).copy()
        d = self.pos(self.dest).copy()
        base = face_yaw(self.obs["blocks"][self.target]["quat"])
        dest_yaw = face_yaw(self.obs["blocks"][self.dest]["quat"])
        delta = (dest_yaw - base + np.pi / 4) % (np.pi / 2) - np.pi / 4
        cands = []
        for k in range(4):
            psi = wrap(base + k * np.pi / 2)
            if not np.radians(-85) < psi < np.radians(100):
                continue
            x = np.array([np.cos(psi), np.sin(psi)])
            cost = 0.3 * abs(psi - self.PSI_PREF)
            for name in self.filt:
                if name == self.target:
                    continue
                o = self.pos(name)
                if o[2] > 0.86:
                    continue
                # thumb (behind the cube) and finger tips (ahead of it)
                for off, clear in ((-0.05, 0.065), (0.055, 0.06)):
                    dist = np.linalg.norm(c[:2] + off * x - o[:2])
                    cost += 40 * max(0, clear - dist)
            pref = -0.6 * np.clip((psi - 0.2) / 0.8, -1, 1)
            for rho in (0.0, 0.3, -0.3, 0.6, -0.6):
                cands.append((cost + 0.3 * abs(rho - 0.5 * pref), psi, rho))
        cands.sort()
        best = None
        for cost, psi, rho in cands:
            if best is not None and cost >= best[0]:
                break
            R = grasp_rot(psi, rho)
            q = None
            for z in (c[2] + 0.007, c[2] + 0.105):
                k_, q = self.pose_cost(np.array([c[0], c[1], z]), R, q)
                cost += k_
                if best is not None and cost >= best[0]:
                    break
            if best is not None and cost >= best[0]:
                continue
            pcost, psi2 = self.place_cost(R, psi, delta, d)
            cost += pcost
            if best is None or cost < best[0]:
                best = (cost, psi, rho, psi2)
        cost, psi, rho, psi2 = best
        print(f"plan psi={np.degrees(psi):.0f} roll={rho:.1f} place={np.degrees(psi2):.0f} cost={cost:.2f}")
        return psi, grasp_rot(psi, rho), psi2

    def place_cost(self, R, psi, delta, d):
        """Best placement heading for a grasp orientation R: (cost, heading)."""
        options = [wrap(psi + delta), psi]
        options += [wrap(psi + delta + e) for e in (-np.pi / 2, np.pi / 2)]
        options += [np.radians(a) for a in (15, -15, 45)]
        best = None
        q = None
        for i, o in enumerate(options):
            cost = 0.03 * i + 0.1 * abs(wrap(o - psi))
            if best is not None and cost >= best[0]:
                continue
            R2 = rot_from_vec(Z * wrap(o - psi)) @ R
            for h in (0.055, 0.11):
                k_, q = self.pose_cost(d + [0, 0, h], R2, q)
                cost += k_
                if best is not None and cost >= best[0]:
                    break
            if best is None or cost < best[0]:
                best = (cost, o)
            if cost < 0.08:
                break
        return best

    def on_target(self):
        a = self.pos(self.target)
        b = self.pos(self.dest)
        return np.linalg.norm(a[:2] - b[:2]) < 0.018 and abs(a[2] - b[2] - 0.05) < 0.008

    # ---------------------------------------------------------------- program
    def program(self):
        attempt = 0
        while True:
            if self.on_target() and np.linalg.norm(self.site() - self.pos(self.target)) > 0.09 \
                    and self.closure < 0.05:
                yield from self.wait(0.6)
                if self.on_target():
                    yield from self.wait(0.6)
                    continue
            ok = yield from self.grasp(attempt)
            if ok:
                yield from self.place()
            else:
                print(f"t={self.obs['t']:.2f} grasp failed")
            attempt += 1

    def grasp(self, attempt):
        if self.closure > 0.0:
            yield from self.ramp(0.0, 0.4)
        if np.max(np.abs(self.q_des - np.array(self.obs["qpos"][:7]))) > 0.2:
            yield from self.go_home()
        # make sure the hand is above everything before moving sideways
        if self.p_cmd[2] < 0.9:
            up = self.p_cmd.copy()
            up[2] = 0.92
            yield from self.move(up, speed=0.2)
        psi, R, self.psi2 = self.choose_grasp(attempt)
        self.psi = psi
        c = self.pos(self.target).copy()
        yield from self.move([c[0], c[1], max(c[2] + 0.105, 0.905)], R, speed=0.3, settle=0.5, tol=0.012)
        c = self.pos(self.target).copy()
        x = np.array([np.cos(psi), np.sin(psi), 0.0])
        # small variations on retries
        dz = self.GRASP_DZ + [0.0, -0.002, 0.006, 0.012][attempt % 4]
        dx = self.GRASP_DX + [0.0, 0.004, -0.004, 0.0][attempt % 4]
        side = R[:, 2]
        g = c + dx * x + self.GRASP_DL * np.array([side[0], side[1], 0.0])
        g[2] = max(c[2] + dz, self.robot.table_height + self.MIN_Z)
        yield from self.move(g + [0, 0, 0.04], speed=0.2, settle=0.3, tol=0.008)
        c = self.pos(self.target).copy()
        g[:2] = c[:2] + dx * x[:2] + self.GRASP_DL * side[:2]
        yield from self.move(g, speed=0.1, settle=0.6, tol=0.005)
        print(f"t={self.obs['t']:.2f} at grasp, err={np.round(self.site() - g, 3)}")
        yield from self.ramp(0.45, 0.3)
        yield from self.ramp(1.0, 0.4)
        yield from self.wait(0.15)
        z0 = self.pos(self.target)[2]
        up = self.p_cmd.copy()
        up[2] = 0.915
        yield from self.move(up, speed=0.2)
        yield from self.wait(0.1)
        return self.pos(self.target)[2] - z0 > 0.04 and self.holding()

    def go_home(self):
        """The arm is stuck on something: return to the start posture in joint space."""
        print(f"t={self.obs['t']:.2f} arm blocked, going home")
        q0 = np.array(self.obs["qpos"][:7], float)
        goal = np.clip(self.home, self.lo, self.hi)
        n = int(np.ceil(np.max(np.abs(goal - q0)) / 0.05)) + 1
        self.integ[:] = 0
        for i in range(1, n + 1):
            self.q_des = q0 + (goal - q0) * i / n
            self.p_cmd, self.R_cmd = self.fk(self.q_des)
            yield self.action(solve=False)

    def holding(self):
        return np.linalg.norm(self.pos(self.target) - self.site()) < 0.055

    def cube_tilt(self):
        """Rotation vector that would bring the held cube's faces level."""
        Rc = mat_from_quat(self.obs["blocks"][self.target]["quat"])
        i = int(np.argmax(np.abs(Rc[2])))
        a = Rc[:, i] * np.sign(Rc[2, i])
        axis = np.cross(a, Z)
        s = np.linalg.norm(axis)
        if s < 1e-6:
            return np.zeros(3)
        return axis / s * np.arctan2(s, a[2])

    def place(self):
        d = self.pos(self.dest)
        rel = self.site_mat().T @ (self.site() - self.pos(self.target))
        tilt = self.cube_tilt()
        # rotate during transport so the cube arrives level (if the arm can reach that)
        chosen = None
        for yaw_extra, level in ((0, 1), (np.pi / 2, 1), (-np.pi / 2, 1), (0, 0)):
            R = rot_from_vec(Z * wrap(self.psi2 + yaw_extra - self.psi)) @ rot_from_vec(level * tilt) @ self.R_cmd
            above = np.array([d[0], d[1], d[2] + 0.11]) + R @ rel
            _, ep, er = self.solve(above, R, first=self.q_des)
            _, ep2, er2 = self.solve(above - [0, 0, 0.055], R, first=self.q_des)
            score = max(ep, ep2) + 0.1 * max(er, er2) + (0.01 if not level else 0.0)
            if chosen is None or score < chosen[0]:
                chosen = (score, R, above)
            if max(ep, ep2) < 0.008 and max(er, er2) < 0.1:
                chosen = (score, R, above)
                break
        _, R, above = chosen
        yield from self.move(above, R, speed=0.25, wspeed=1.2, settle=0.4, tol=0.015)
        if not self.holding():
            print("lost cube in transport")
            return

        off = self.site() - self.pos(self.target)
        h = 0.085  # desired height of held cube centre above destination centre
        t0 = self.obs["t"]
        touch = 0
        while True:
            if not self.holding():
                print("lost cube while lowering")
                return
            cube = self.pos(self.target)
            d = self.pos(self.dest)
            off = 0.7 * off + 0.3 * (self.site() - cube)
            # level the cube
            tilt = self.cube_tilt()
            if np.linalg.norm(tilt) > 0.02:
                if np.linalg.norm(rotvec(self.R_cmd @ self.site_mat().T)) < 0.15:
                    R_new = rot_from_vec(0.06 * tilt) @ self.R_cmd
                    pa, Ra = self.fk(self.ik(self.p_cmd, R_new, self.q_des, 10, qref=self.q_des))
                    if np.linalg.norm(pa - self.p_cmd) < 0.004 and np.linalg.norm(rotvec(R_new @ Ra.T)) < 0.03:
                        self.R_cmd = R_new
            exy = np.linalg.norm(cube[:2] - d[:2])
            height = cube[2] - d[2]
            elapsed = self.obs["t"] - t0
            tol = 0.005 if elapsed < 2.5 else 0.012
            if exy < tol and np.linalg.norm(tilt) < (0.08 if elapsed < 2.5 else 0.3):
                h = max(h - 0.004, 0.0485)
            elif exy > 0.02 and height < 0.062:
                h = min(h + 0.004, 0.075)
            if elapsed > 3.0 and exy < 0.015 and height > 0.0512:
                h = max(h - 0.003, 0.040)  # something (often the thumb) rests on the cube below: push down
            goal = np.array([d[0], d[1], d[2] + h]) + off
            step = goal - self.p_cmd
            n = np.linalg.norm(step)
            if n > 0.008:
                step *= 0.008 / n
            self.p_cmd = self.p_cmd + step
            if exy < 0.015 and (height < 0.0512 or (h <= 0.049 and height < 0.054)):
                touch += 1
            else:
                touch = 0
            if touch >= 5:
                break
            if elapsed > 5.0:
                print(f"lowering timeout exy={exy:.3f} height={height:.3f}")
                break
            yield self.action()

        print(f"t={self.obs['t']:.2f} release exy={np.linalg.norm(cube[:2]-d[:2]):.4f} h={cube[2]-d[2]:.4f} "
              f"tilt={np.linalg.norm(self.cube_tilt()):.3f}")
        yield from self.release()

    def release(self):
        # open the thumb, then the fingers while backing away along the pinch axis
        x = self.site_mat()[:, 0].copy()
        x[2] = 0
        x /= np.linalg.norm(x)
        yield from self.ramp(0.5, 0.24)
        for i in range(10):
            self.closure = 0.5 * (1 - (i + 1) / 10)
            self.p_cmd = self.p_cmd - 0.001 * x + np.array([0, 0, 0.0012])
            yield self.action()
        up = self.p_cmd.copy()
        up[2] = max(up[2] + 0.065, 0.945)
        yield from self.move(up, speed=0.15)
        back = up + np.array([-0.04, -0.03, 0.0])
        yield from self.move(back, speed=0.2)
        yield from self.wait(0.6)

    # ----------------------------------------------------------------
    def act(self, obs):
        self.update(obs)
        if self.gen is None:
            self.gen = self.program()
        try:
            return next(self.gen)
        except Exception as e:  # never crash; restart the program
            print("error", repr(e))
            self.gen = self.program()
            return np.r_[np.array(obs["arm_target"], float), self.closure]
