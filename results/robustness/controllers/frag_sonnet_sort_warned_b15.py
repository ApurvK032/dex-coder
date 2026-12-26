import numpy as np
import mujoco

TABLE = 0.78


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot_err(Rc, R):
    return 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))


def interp_rot(R0, R1, a):
    q0, q1, v = np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(q0, R0.ravel())
    mujoco.mju_mat2Quat(q1, R1.ravel())
    mujoco.mju_subQuat(v, q1, q0)
    q = q0.copy()
    mujoco.mju_quatIntegrate(q, v, a)
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, q)
    return out.reshape(3, 3)


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.adr = np.array(robot.arm_qpos_adr)
        self.vadr = np.array(robot.arm_dof_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.home = np.array(robot.home_arm)
        self.target = task["target"]
        self.dest = task["destination"]
        self.bin = np.array(robot.bin_xy[self.dest])
        self.delta = np.zeros(7)          # estimated joint sensor offset (sensed - true)
        self.stuck = {}                   # joint index -> fixed sensed value
        self.limp = {"thumb": False, "index": False, "middle": False}
        self.q_cmd = self.home.copy()
        self.c_cmd = 0.0
        self.obs = None
        self.regrasps = 0
        self.bad_spots = []
        self.hand_q = np.zeros(7)
        self.filt = {}
        self.gen = None
        # controller gains for contact detection
        kp, kd = np.full(7, 500.0), np.full(7, 15.0)
        for i, name in enumerate(robot.arm_joints):
            jid = self.m.joint(name).id
            for a in range(self.m.nu):
                if self.m.actuator_trnid[a, 0] == jid:
                    kp[i] = self.m.actuator_gainprm[a, 0]
                    kd[i] = -self.m.actuator_biasprm[a, 2]
        self.kp, self.kd = kp, kd
        self.hand_geoms = []
        for g in range(self.m.ngeom):
            bn = self.m.body(self.m.geom_bodyid[g]).name
            if (bn.startswith("right_hand") or bn.startswith("right_wrist")) and (
                    self.m.geom_contype[g] or self.m.geom_conaffinity[g]):
                did = self.m.geom_dataid[g]
                if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    a, n = self.m.mesh_vertadr[did], self.m.mesh_vertnum[did]
                    V = self.m.mesh_vert[a:a + n]
                    V = V[::max(1, n // 200)]
                else:
                    s = self.m.geom_size[g]
                    V = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])])
                self.hand_geoms.append((g, bn, np.array(V, dtype=float)))

    # ------------------------------------------------------------------ basics
    def act(self, obs):
        self.obs = obs
        for name, b in obs["blocks"].items():
            p = np.array(b["pos"], dtype=float)
            f = self.filt.get(name)
            if f is None or np.linalg.norm(p - f) > 0.006:
                self.filt[name] = p
            else:
                self.filt[name] = 0.6 * f + 0.4 * p
        if self.gen is None:
            self.q_cmd = np.array(obs["arm_target"], dtype=float)
            self.gen = self.run()
        try:
            return next(self.gen)
        except StopIteration:
            return np.r_[self.q_cmd, self.c_cmd]
        except Exception as e:          # never crash the episode: start the routine again
            self.log("error, restarting:", repr(e))
            self.gen = self.run()
            return np.r_[self.q_cmd, self.c_cmd]

    def step(self):
        yield np.r_[self.q_cmd, self.c_cmd]

    def wait(self, n):
        for _ in range(n):
            yield from self.step()

    def log(self, *a):
        print("t=%.2f" % self.obs["t"], *a)

    # ------------------------------------------------------------------ kinematics
    def fk(self, q_true, hand=None):
        d = self.d
        d.qpos[self.adr] = q_true
        d.qpos[self.hadr] = self.hand_q if hand is None else hand
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def site_obs(self):
        """Best estimate of the true grasp site pose now."""
        return self.fk(np.array(self.obs["qpos"][:7]) - self.delta)

    def jac(self, point=None, body=None):
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        if point is None:
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
        else:
            mujoco.mj_jac(self.m, self.d, jp, jr, point, body)
        return jp[:, self.vadr], jr[:, self.vadr]

    def ik(self, p, R, q0, iters=80, wr=0.3):
        lo = np.maximum(self.lo, self.lo - self.delta)
        hi = np.minimum(self.hi, self.hi - self.delta)
        hi[1] = min(hi[1], -0.12)     # elbow out, so the upper arm never jams on the torso
        q = np.clip(q0, lo, hi)
        free = np.ones(7)
        for i, v in self.stuck.items():
            q[i] = v - self.delta[i]
            free[i] = 0.0
        best = None
        for _ in range(iters):
            pc, Rc = self.fk(q)
            ep = p - pc
            er = rot_err(Rc, R)
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
                break
            jp, jr = self.jac()
            J = np.vstack([jp, wr * jr]) * free
            e = np.r_[ep, wr * er]
            A = J @ J.T + 2e-4 * np.eye(6)
            dq = J.T @ np.linalg.solve(A, e)
            null = (self.home - self.delta - q) * free
            dq += 0.03 * (null - J.T @ np.linalg.solve(A, J @ null))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        pc, Rc = self.fk(q)
        err = np.linalg.norm(p - pc) + 0.1 * np.linalg.norm(rot_err(Rc, R))
        return q, err

    def hand_vertices(self, q_true, hand=None):
        """World vertices of the hand's collision geoms, with owning body ids."""
        self.fk(q_true, hand)
        pts, bodies = [], []
        for g, bn, V in self.hand_geoms:
            if self.limp["thumb"] and "thumb" in bn:
                continue
            W = V @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
            pts.append(W)
            bodies.append(np.full(len(W), self.m.geom_bodyid[g]))
        return np.vstack(pts), np.concatenate(bodies)

    # ------------------------------------------------------------------ contact detection
    def residual(self):
        o = self.obs
        return (np.array(o["arm_target"]) - np.array(o["qpos"][:7])
                - self.kd / self.kp * np.array(o["qvel"][:7]))

    def contact_force(self, base, hist):
        hist.append(self.residual())
        r = np.mean(hist[-2:], axis=0) - base
        for i in self.stuck:
            r[i] = 0
        q = np.array(self.obs["qpos"][:7]) - self.delta
        self.fk(q)
        J = self.jac()[0]
        tau = self.kp * r
        # magnitude of the end-point force that best explains the servo torques
        F = np.linalg.lstsq(J @ J.T + 1e-4 * np.eye(3), -J @ tau, rcond=None)[0]
        return np.linalg.norm(F), np.max(np.abs(r))

    # ------------------------------------------------------------------ motion
    def goto_joint(self, q_goal, speed=0.06, settle=True, tol=0.012):
        q_goal = np.clip(q_goal, self.lo, self.hi)
        q0 = self.q_cmd.copy()
        n = max(1, int(np.ceil(np.max(np.abs(q_goal - q0)) / speed)))
        for k in range(n):
            self.q_cmd = q0 + (q_goal - q0) * (k + 1) / n
            yield from self.step()
        if settle:
            yield from self.settle(tol)

    def settle(self, tol=0.012, max_steps=30):
        for k in range(max_steps):
            o = self.obs
            moving = [i for i in range(7) if i not in self.stuck]
            if (np.max(np.abs(np.array(o["arm_target"]) - self.q_cmd)[moving]) < 2e-3
                    and np.max(np.abs(np.array(o["qpos"][:7]) - self.q_cmd)[moving]) < tol
                    and np.max(np.abs(o["qvel"][:7])) < 0.15):
                return
            yield from self.step()

    def cart(self, p1, R1, speed=0.15, monitor=None, settle=True, wr=0.3):
        """Straight-line motion of the (estimated true) grasp site. Returns True if monitor fired."""
        p0, R0 = self.fk(self.q_cmd - self.delta)
        ang = np.linalg.norm(rot_err(R0, R1))
        dist = np.linalg.norm(p1 - p0)
        n = max(1, int(np.ceil(max(dist / (speed * 0.04), ang / 0.06))))
        q = self.q_cmd - self.delta
        for k in range(n):
            a = (k + 1) / n
            q, _ = self.ik(p0 + a * (p1 - p0), interp_rot(R0, R1, a), q, iters=12, wr=wr)
            self.q_cmd = self.q_cmd + np.clip(q + self.delta - self.q_cmd, -0.075, 0.075)
            yield from self.step()
            if monitor is not None and monitor():
                return True
        if settle:
            for _ in range(30):
                if (np.max(np.abs(np.array(self.obs["arm_target"]) - self.q_cmd)) < 2e-3
                        and np.max(np.abs(self.obs["qvel"][:7])) < 0.12):
                    break
                yield from self.step()
                if monitor is not None and monitor():
                    return True
        return False

    def travel(self, p, R, z_safe=0.94, speed=0.2):
        """Move to p without sweeping low over the table: up, across, down."""
        pc, Rc = self.fk(self.q_cmd - self.delta)
        if np.linalg.norm(pc[:2] - p[:2]) > 0.035:
            zs = max(z_safe, p[2])
            if pc[2] < zs - 0.01:
                yield from self.cart(np.array([pc[0], pc[1], zs]), Rc, speed=speed, settle=False)
            yield from self.cart(np.array([p[0], p[1], zs]), R, speed=speed, settle=False)
        yield from self.cart(p, R, speed=speed)

    def hold_here(self):
        self.q_cmd = np.array(self.obs["qpos"][:7], dtype=float)

    # ------------------------------------------------------------------ planning
    def others(self):
        return [self.filt[n] for n in self.filt if n != self.target]

    def grasp_frame(self, az):
        """Orientation of the grasp site. az: heading of the pinch axis (top grasp)
        or of the palm normal (side grasp, used when the thumb is dead)."""
        if not self.limp["thumb"]:
            x = np.array([np.cos(az), np.sin(az), 0.0])
            y = np.array([0.0, 0.0, -1.0])
            return np.column_stack([x, y, np.cross(x, y)])
        y = np.array([np.cos(az), np.sin(az), 0.0])
        z = np.array([0.0, 0.0, 1.0])
        return np.column_stack([np.cross(y, z), y, z])

    def grasp_point(self, cube, R, extra):
        """Desired site position for a cube at `cube`."""
        if not self.limp["thumb"]:
            lat = 0.0
            if self.limp["index"] and not self.limp["middle"]:
                lat = 0.013
            elif self.limp["middle"] and not self.limp["index"]:
                lat = -0.013
            p = cube + extra[0] * R[:, 0] + (lat + extra[1]) * R[:, 2]
            p[2] = cube[2] + 0.008 + extra[2]
        else:
            p = cube - R @ np.array([0.0, -0.026, -0.01])
            p += extra[0] * R[:, 0] + extra[1] * R[:, 1]
            p[2] += extra[2]
        return p

    def choose_grasp(self, extra):
        cube = self.filt[self.target].copy()
        yaw = self.obs["blocks"][self.target]["yaw"]
        pref = np.pi / 2 if self.limp["thumb"] else 0.4
        best = None
        for k in range(4):
            az = wrap(yaw + k * np.pi / 2)
            if abs(wrap(az - pref)) > 2.0:
                continue
            R = self.grasp_frame(az)
            p = self.grasp_point(cube, R, extra)
            q1, e1 = self.ik(p + [0, 0, 0.09], R, self.home - self.delta, iters=150)
            q2, e2 = self.ik(p, R, q1, iters=80)
            cost = 40 * (e1 + e2) + 0.35 * abs(wrap(az - pref))
            cost += 2.0 * (self.self_collision(q1) + self.self_collision(q2))
            # keep fingers and thumb away from the other cubes
            x = R[:, 0]
            for o in self.others():
                for off in ([-0.05, 0.05] if not self.limp["thumb"] else [-0.05, 0.08]):
                    dist = np.linalg.norm((cube + off * x - o)[:2])
                    cost += 25 * max(0.0, 0.065 - dist)
            # the closing fingers sweep 7-11 cm beyond the cube: keep that clear of cubes and bins
            if not self.limp["thumb"]:
                for o in self.others():
                    for s in (0.075, 0.095):
                        for w in (-0.028, 0.028):
                            dist = np.linalg.norm((cube + s * x + w * R[:, 2] - o)[:2])
                            cost += 8 * max(0.0, 0.045 - dist)
                for bxy in self.r.bin_xy.values():
                    if np.linalg.norm(cube[:2] - bxy) < 0.07:
                        continue
                    for s in (0.06, 0.08, 0.10):
                        for w in (-0.035, 0.035):
                            pt = (cube + s * x + w * R[:, 2])[:2]
                            if np.max(np.abs(pt - bxy)) < 0.068:
                                cost += 0.5
            if best is None or cost < best[0]:
                best = (cost, az, R, p, q1)
        return best

    def obstructed(self, R):
        """Would the open fingers, closing on the target, sweep into a cube or bin?"""
        if self.limp["thumb"]:
            return False
        cube = self.filt[self.target]
        x, z = R[:, 0], R[:, 2]
        for s in (0.075, 0.095):
            for w in (-0.032, 0.032):
                pt = (cube + s * x + w * z)[:2]
                if any(np.linalg.norm(pt - o[:2]) < 0.045 for o in self.others()):
                    return True
                for bxy in self.r.bin_xy.values():
                    if np.linalg.norm(cube[:2] - bxy) > 0.07 and np.max(np.abs(pt - bxy)) < 0.068:
                        return True
        return False

    # ------------------------------------------------------------------ hardware test
    def hand_test_update(self):
        h = np.array(self.obs["qpos"][7:], dtype=float)
        self.limp["index"] = bool(h[3] < 0.6)
        self.limp["middle"] = bool(h[5] < 0.6)
        self.limp["thumb"] = bool(h[1] > -0.1 or h[2] > -0.15)

    # ------------------------------------------------------------------ calibration by touch
    def probe_spot(self, R):
        cube = self.filt[self.target]
        q, _ = self.ik(np.array([0.24, -0.2, 0.86]), R, self.home - self.delta, iters=150)
        V, _ = self.hand_vertices(q, hand=np.array([0, 0.25, 0, 0, 0, 0, 0.0]))
        p, _ = self.fk(q)
        low = V[V[:, 2] < V[:, 2].min() + 0.06][:, :2] - p[:2]
        best = None
        tip = V[V[:, 2] < V[:, 2].min() + 0.02][:, 0].min() - p[0]
        x_min = 0.18 if self.limp["thumb"] else min(0.29, max(0.17, 0.198 - tip))
        for x in np.arange(x_min, 0.33, 0.012):
            for y in np.arange(-0.325, -0.11, 0.012):
                P = low + [x, y]
                clear = 1.0
                # sensor faults shift the hand mostly along x, so keep extra room that way
                for n, c in self.filt.items():
                    dd = np.abs(P - c[:2])
                    dd[:, 0] = np.maximum(dd[:, 0] - 0.04, 0)
                    clear = min(clear, np.min(np.linalg.norm(dd, axis=1)) - 0.035)
                for bxy in self.r.bin_xy.values():
                    dd = np.maximum(np.abs(P - np.array(bxy)) - [0.107, 0.066], 0)
                    clear = min(clear, np.min(np.linalg.norm(dd, axis=1)))
                if any(np.hypot(x - bx, y - by) < 0.05 for bx, by in self.bad_spots):
                    continue
                score = min(clear, 0.055) * 10 - np.hypot(x - cube[0], y - cube[1])
                if best is None or score > best[0]:
                    best = (score, x, y, clear)
        if best is None:
            return np.array([0.24, -0.18]), 0.0
        return np.array(best[1:3]), best[3]

    def calibrate(self):
        cube = self.filt[self.target]
        yaw_pref = np.pi / 2 if self.limp["thumb"] else 0.4
        R = self.grasp_frame(yaw_pref)
        xy, clear = self.probe_spot(R)
        # site height such that the lowest hand point is 6.5 cm above the table
        p = np.array([xy[0], xy[1], 0.88])
        q, _ = self.ik(p, R, self.home - self.delta, iters=150)
        V, _ = self.hand_vertices(q, hand=np.array([0, 0.25, 0, 0, 0, 0, 0.0]))
        below = self.fk(q)[0][2] - V[:, 2].min()
        p[2] = TABLE + below + 0.065
        q, err = self.ik(p, R, q)
        self.log("probe at", np.round(p, 3), "clear", round(float(clear), 3), "ikerr", round(float(err), 3))
        yield from self.travel(p, R)
        self.check_stuck()
        # make sure the hand is open before touching
        self.c_cmd = 0.0
        for _ in range(30):
            if self.obs["closure"] < 0.01 and max(self.obs["qpos"][10], self.obs["qpos"][12]) < 0.15:
                break
            yield from self.step()
        samples = []
        for _ in range(4):
            yield from self.step()
            samples.append(self.residual())
        base = np.mean(samples, axis=0)
        hist = []
        hit = {}
        count = [0]

        def mon():
            F, rm = self.contact_force(base, hist)
            count[0] = count[0] + 1 if (F > 14 or rm > 0.012) else 0
            if count[0] >= 2:          # one noisy sample is not a contact
                hit["q"] = np.array(self.obs["qpos"][:7], dtype=float)
                hit["h"] = np.array(self.obs["qpos"][7:], dtype=float)
                hit["F"] = F
                return True
            return False

        yield from self.cart(p - [0, 0, 0.145], R, speed=0.045, monitor=mon, settle=True)
        if not hit:
            self.log("probe: no contact")
            yield from self.cart(p, R, speed=0.12, settle=False)
            return
        self.hold_here()
        V, _ = self.hand_vertices(hit["q"] - self.delta, hit["h"])
        err = V[V[:, 0] > 0.141][:, 2].min() - TABLE
        if abs(err) > 0.056 and not self.bad_spots:
            # too large to be a sensor fault: probably touched something else, try elsewhere
            self.log("probe: implausible height error", round(float(err), 3))
            self.bad_spots.append((xy[0], xy[1]))
            pc, Rc = self.fk(self.q_cmd - self.delta)
            yield from self.cart(pc + [0, 0, 0.08], R, speed=0.15, settle=False)
            yield from self.calibrate()
            return
        self.update_delta(hit["q"], hit["h"])
        pc, Rc = self.fk(self.q_cmd - self.delta)
        yield from self.cart(pc + [0, 0, 0.06], R, speed=0.15, settle=False)

    def update_delta(self, q_s, hand):
        sig = np.array([0.14, 0.03, 0.02, 0.035, 0.01, 0.025, 0.01])
        for i in self.stuck:
            sig[i] = 1e-6
        S = np.diag(sig ** 2)
        d = np.zeros(7)
        first = None
        for _ in range(4):
            V, B = self.hand_vertices(q_s - d, hand)
            on = V[:, 0] > 0.141          # the table starts at x = 0.14
            V, B = V[on], B[on]
            i = int(np.argmin(V[:, 2]))
            e = V[i, 2] - TABLE
            if first is None:
                first = e
                if abs(e) < 0.007:
                    self.log("probe: contact height error %.4f, sensors ok" % e)
                    return
            J = self.jac(V[i], int(B[i]))[0][2]
            d = S @ J * ((e + J @ d) / (J @ S @ J + 0.002 ** 2))
        d = np.clip(d, -0.2, 0.2)
        self.delta = d
        self.log("probe: height error %.4f -> delta" % first, np.round(d, 3))

    def check_stuck(self):
        o = self.obs
        if np.max(np.abs(np.array(o["arm_target"]) - self.q_cmd)) > 2e-3:
            return
        err = np.array(o["qpos"][:7]) - self.q_cmd
        for i in range(7):
            if i not in self.stuck and abs(err[i]) > 0.12 and abs(o["qvel"][i]) < 0.05:
                self.stuck[i] = float(o["qpos"][i])
                self.log("joint", i, "seems stuck / dead")

    # ------------------------------------------------------------------ task
    def lifted(self):
        c = self.filt[self.target]
        p, _ = self.site_obs()
        return c[2] > TABLE + 0.06 and np.linalg.norm(c - p) < 0.11

    def in_bin(self):
        c = self.filt[self.target]
        return (np.all(np.abs(c[:2] - self.bin) < self.r.bin_inner_half_size)
                and c[2] < TABLE + self.r.bin_wall_height)

    def grasp(self, extra):
        cost, az, R, p, q_pre = self.choose_grasp(extra)
        self.log("grasp attempt cube", np.round(self.filt[self.target], 3), "az", round(float(az), 2),
                 "extra", extra, "cost", round(float(cost), 2))
        start = self.filt[self.target].copy()
        # with something in the fingers' way, pre-curl them so they come down closer in
        pre = 0.3 if self.obstructed(R) else 0.0
        self.c_cmd = pre
        yield from self.travel(p + [0, 0, 0.09], R)
        for _ in range(20):
            if abs(self.obs["closure"] - pre) < 0.01 and np.max(np.abs(self.obs["qvel"][7:])) < 0.3:
                break
            yield from self.step()
        # refresh the cube position just before descending
        p = self.grasp_point(self.filt[self.target].copy(), R, extra)
        yield from self.cart(p + [0, 0, 0.06], R, speed=0.15, settle=True)
        base = self.residual()
        hist = []
        early = {}

        def mon():
            F, rm = self.contact_force(base, hist)
            if F > 18 or rm > 0.016:
                early["z"] = self.site_obs()[0][2]
                early["q"] = np.array(self.obs["qpos"][:7], dtype=float)
                return True
            return False

        # (side grasp: brushing past things on the way down is normal, so do not abort)
        hit = yield from self.cart(p, R, speed=0.09, monitor=None if self.limp["thumb"] else mon, settle=True)
        if hit:
            self.log("contact while descending, height above goal", round(float(early["z"] - p[2]), 3))
            self.hold_here()
            if early["z"] - p[2] > 0.014:
                pc, _ = self.fk(self.q_cmd - self.delta)
                yield from self.cart(pc + [0, 0, 0.08], R, speed=0.15)
                return False
        yield from self.wait(2)
        for k in range(10):
            self.c_cmd = pre + (1 - pre) * (k + 1) / 10
            yield from self.step()
        for _ in range(25):
            if self.obs["closure"] > 0.99 and np.max(np.abs(self.obs["qvel"][7:])) < 0.2:
                break
            yield from self.step()
        yield from self.wait(5)
        pc, _ = self.fk(self.q_cmd - self.delta)
        down = pc.copy()
        cube_z, site_z = self.filt[self.target][2], self.site_obs()[0][2]
        yield from self.cart(np.array([p[0], p[1], max(pc[2], p[2]) + 0.11]), R, speed=0.13)
        yield from self.wait(2)
        ok = self.lifted()
        slip = (self.site_obs()[0][2] - site_z) - (self.filt[self.target][2] - cube_z)
        hang = self.site_obs()[0][2] - self.filt[self.target][2]
        if ok and not self.limp["thumb"] and (slip > 0.01 or hang > 0.019) and self.regrasps < 2:
            # held only by an edge: put it back and take a better grip
            self.regrasps += 1
            self.log("weak grip, slip", round(float(slip), 3))
            yield from self.cart(down, R, speed=0.1)
            self.c_cmd = 0.0
            yield from self.wait(8)
            for _ in range(20):
                if self.obs["closure"] < 0.01 and max(self.obs["qpos"][10], self.obs["qpos"][12]) < 0.2:
                    break
                yield from self.step()
            yield from self.cart(down + [0, 0, 0.1], R, speed=0.12)
            return False
        self.log("lifted" if ok else "grasp failed", "cube", np.round(self.filt[self.target], 3),
                 "moved", np.round(self.filt[self.target] - start, 3))
        if ok:
            self.R_grasp, self.az = R, az
        return ok

    def place_orientation(self, p_site):
        left = self.bin[1] > -0.18
        if self.limp["thumb"]:
            cands = [np.pi / 2, np.pi / 2 - 0.4, np.pi / 2 - 0.78, np.pi / 2 + 0.4]
            pref = np.pi / 2 if left else np.pi / 4
        else:
            cands = [np.pi / 4, np.pi / 8, 0.0, -np.pi / 4]
            pref = np.pi / 4 if left else 0.0
        best = None
        for az in cands:
            R = self.grasp_frame(az)
            low = p_site - [0, 0, 0.07]
            q, e1 = self.ik(low, R, self.home - self.delta, iters=150)
            bad = self.self_collision(q)
            q2, e2 = self.ik(p_site, R, q, iters=80)
            bad += self.self_collision(q2)
            cost = 40 * (e1 + e2) + 0.25 * abs(wrap(az - pref)) + 2.0 * bad
            if best is None or cost < best[0]:
                best = (cost, az, R)
        return best[2]

    def self_collision(self, q_true):
        """1 if the arm would press into the robot's own body at this pose."""
        self.fk(q_true)
        mujoco.mj_collision(self.m, self.d)
        for i in range(self.d.ncon):
            g = self.d.contact[i].geom
            a = self.m.body(self.m.geom_bodyid[g[0]]).name
            b = self.m.body(self.m.geom_bodyid[g[1]]).name
            if self.d.contact[i].dist < -0.001 and (a.startswith("right") or b.startswith("right")):
                if "torso_link" in (a, b) or "pelvis" in (a, b) or (
                        a.startswith("right") and b.startswith("right") and "hand" not in a + b):
                    return 1
        return 0

    def place(self):
        side = self.limp["thumb"]
        # set the cube down almost on the bin floor, so that opening cannot flick it out
        z_release = TABLE + (0.05 if side else 0.04)
        z_travel = TABLE + 0.14
        p, R = self.site_obs()
        local = [R.T @ (self.filt[self.target] - p)]

        def site_for(cube_des, Rt):
            pc, Rc = self.site_obs()
            meas = Rc.T @ (self.filt[self.target] - pc)
            local[0] = 0.5 * local[0] + 0.5 * meas
            return cube_des - Rt @ local[0]

        def lost():
            pc, _ = self.site_obs()
            return np.linalg.norm(self.filt[self.target] - pc) > 0.13

        goal = np.array([self.bin[0], self.bin[1], z_travel])
        Rp = self.place_orientation(goal - self.R_grasp @ local[0])
        # up, then across at a safe height
        c = self.filt[self.target].copy()
        p, R = self.site_obs()
        if c[2] < z_travel - 0.015:
            if (yield from self.cart(site_for(np.array([c[0], c[1], z_travel]), R), R, speed=0.15,
                                     monitor=lost, settle=False)):
                return False
        if (yield from self.cart(site_for(goal, Rp), Rp, speed=0.17, monitor=lost)):
            return False
        # closed-loop correction on the measured cube position
        aim = goal.copy()
        for it in range(3):
            c = self.filt[self.target]
            err = goal - c
            if np.linalg.norm(err) < 0.012:
                break
            aim = aim + np.clip(err, -0.06, 0.06)
            pc, Rc = self.fk(self.q_cmd - self.delta)
            obs_p, obs_R = self.site_obs()
            if (yield from self.cart(pc + np.clip(err, -0.06, 0.06), Rp, speed=0.12, monitor=lost)):
                return False
        # descend, correcting sideways as we go
        low = np.array([self.bin[0], self.bin[1], z_release])
        if not side:
            low[:2] -= 0.012 * Rp[:2, 0]       # leave the fingers room to open
        for frac in (0.5, 1.0):
            z = z_travel + frac * (z_release - z_travel)
            for it in range(2):
                c = self.filt[self.target]
                err = np.array([low[0], low[1], z]) - c
                if it == 1 and np.linalg.norm(err) < 0.012:
                    break
                pc, _ = self.fk(self.q_cmd - self.delta)
                if (yield from self.cart(pc + np.clip(err, -0.07, 0.07), Rp, speed=0.1, monitor=lost)):
                    return False
        # never let go unless the cube really is over the bin
        for it in range(3):
            c = self.filt[self.target]
            if np.max(np.abs(c[:2] - low[:2])) < 0.022 and c[2] < z_release + 0.03:
                break
            err = low - c
            pc, _ = self.fk(self.q_cmd - self.delta)
            if it == 1:
                pc = pc + [0, 0, 0.06]     # lift and come down again in case something blocks
            if (yield from self.cart(pc + np.clip(err, -0.08, 0.08), Rp, speed=0.1, monitor=lost)):
                return False
        c = self.filt[self.target]
        if np.max(np.abs(c[:2] - self.bin)) > 0.045:
            self.log("cannot reach the bin accurately, cube", np.round(c, 3))
        self.log("release at cube", np.round(self.filt[self.target], 3))
        yield from self.release(side)
        return True

    def release(self, side):
        # open all at once: a slow opening lets the fingers drag the cube up the wall
        self.c_cmd = 0.0
        for _ in range(20):
            if self.obs["closure"] < 0.01 and max(self.obs["qpos"][10], self.obs["qpos"][12]) < 0.3:
                break
            yield from self.step()
        yield from self.wait(4)
        pc, Rc = self.fk(self.q_cmd - self.delta)
        if side:
            pc = pc - 0.015 * Rc[:, 1]
            yield from self.cart(pc, Rc, speed=0.06, settle=False)
        yield from self.cart(pc + [0, 0, 0.12], Rc, speed=0.12)
        yield from self.wait(8)

    def run(self):
        # test the fingers on the way: close fully, read the joints, reopen
        self.c_cmd = 1.0
        R = self.grasp_frame(0.4)
        xy, _ = self.probe_spot(R)
        p0, R0 = self.fk(self.q_cmd - self.delta)
        p1 = np.array([xy[0], xy[1], 0.95])
        q = self.q_cmd - self.delta
        n = max(int(np.linalg.norm(p1 - p0) / 0.008), int(np.linalg.norm(rot_err(R0, R)) / 0.06), 1)
        k, held = 0, 0
        while (held < 9 or k < n) and self.obs["t"] < 4.0:
            if k < n:
                k += 1
                a = k / n
                q, _ = self.ik(p0 + a * (p1 - p0), interp_rot(R0, R, a), q, iters=12)
            self.q_cmd = self.q_cmd + np.clip(q + self.delta - self.q_cmd, -0.075, 0.075)
            yield from self.step()
            if self.obs["closure"] > 0.99:
                held += 1
        if held >= 1:
            self.hand_test_update()
        self.log("hand test: limp", self.limp, np.round(self.obs["qpos"][7:], 2))
        self.c_cmd = 0.0

        yield from self.calibrate()

        extras = [(0, 0, 0), (0, 0, -0.008), (0.02, 0, 0), (-0.022, 0, 0), (0, 0.024, 0), (0, -0.024, 0),
                  (0, 0, -0.012), (0.02, 0.022, -0.006), (-0.02, -0.022, -0.006), (0.035, 0, 0),
                  (-0.035, 0, 0), (0, 0.04, 0), (0, -0.04, 0)]
        i = 0
        while True:
            if self.in_bin():
                break
            ok = yield from self.grasp(extras[i % len(extras)])
            if not ok:
                i += 1
                continue
            done = yield from self.place()
            if done and self.in_bin():
                break
            self.log("place failed; cube", np.round(self.filt[self.target], 3))
            self.c_cmd = 0.0
            yield from self.wait(15)
        # finished: hand open and out of the way
        self.c_cmd = 0.0
        while True:
            yield from self.step()
