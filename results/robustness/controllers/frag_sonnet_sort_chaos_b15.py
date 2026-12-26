import numpy as np
import mujoco

SHIFT = np.radians(8.0)
# measured position of a held cube relative to the grasp site, in the site frame
HELD_OFFSET = np.array([-0.002, 0.008, 0.0])
VERBOSE = True
# closure used while approaching: fingers pre-curled so they reach less far
# forward (clear of bin walls and neighbouring cubes) as they close
PRE = 0.3


def log(*a):
    if VERBOSE:
        print(*a)


def rot_down(psi):
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


def rot_err(Rc, Rt):
    return 0.5 * sum(np.cross(Rc[:, k], Rt[:, k]) for k in range(3))


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.aj = np.array(robot.arm_qpos_adr)
        self.hj = np.array(robot.hand_qpos_adr)
        self.dj = np.array(robot.arm_dof_adr)
        self.lo = robot.arm_lower + 0.01
        self.hi = robot.arm_upper - 0.01
        self.home = np.array(robot.home_arm, float)
        self.target = task["target"]
        self.bin = np.array(robot.bin_xy[task["destination"]], float)
        self.table = robot.table_height
        self.delta = 0.0          # assumed shoulder-pitch sensor error
        self.limp = False
        self.cmd = None           # joint command (sensor frame)
        self.grip = 0.0
        self.obs = None
        self.gen = None
        self.history = []         # recent executed arm targets
        self.thumb_geoms = [g for g in range(self.m.ngeom)
                            if self.m.geom_contype[g] and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                            and self.m.body(self.m.geom_bodyid[g]).name.startswith("right_hand_thumb")]

    # ---------------- kinematics (true joint frame) -------------
    def offset(self):
        o = np.zeros(7)
        o[0] = self.delta
        return o

    def fk(self, q):
        self.d.qpos[:] = self.m.qpos0
        self.d.qpos[self.aj] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=100, rest_gain=0.03):
        q = np.clip(q0, self.lo, self.hi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            x, Rx = self.fk(q)
            ep = p - x
            er = rot_err(Rx, R)
            if np.linalg.norm(ep) < 8e-4 and np.linalg.norm(er) < 8e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dj], 0.3 * jr[:, self.dj]])
            e = np.r_[ep, 0.3 * er]
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (rest_gain * (self.home - q))
            n = np.abs(dq).max()
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.lo, self.hi)
        x, Rx = self.fk(q)
        return q, np.linalg.norm(p - x), np.linalg.norm(rot_err(Rx, R))

    # ---------------- observation helpers -----------------------
    def cube(self, name=None):
        return np.array(self.obs["blocks"][name or self.target]["pos"], float)

    def site_true(self):
        q = np.array(self.obs["qpos"][:7]) - self.offset()
        return self.fk(q)

    def cube_in_bin(self):
        c = self.cube()
        return (np.all(np.abs(c[:2] - self.bin) < self.r.bin_inner_half_size - 0.003)
                and c[2] < self.table + self.r.bin_wall_height)

    def blocked(self):
        """The arm is being held back: a joint is well outside its recent targets."""
        if len(self.history) < 4:
            return False
        h = np.array(self.history[-4:])
        q = np.array(self.obs["qpos"][:7])
        out = np.maximum(h.min(0) - q, q - h.max(0))
        return out.max() > 0.016

    # ---------------- motion primitives -------------------------
    def action(self):
        return np.r_[self.cmd, self.grip]

    def move_joint(self, q_true, speed=0.055):
        goal = np.clip(q_true + self.offset(), self.r.arm_lower, self.r.arm_upper)
        start = self.cmd.copy()
        n = max(1, int(np.ceil(np.abs(goal - start).max() / speed)))
        for i in range(1, n + 1):
            self.cmd = start + (goal - start) * (i / n)
            yield self.action()

    def move_line(self, p, R, step=0.01, abort=None, rstep=0.08):
        q = self.cmd - self.offset()
        p0, R0 = self.fk(q)
        quat0 = np.zeros(4)
        quat1 = np.zeros(4)
        mujoco.mju_mat2Quat(quat0, R0.ravel())
        mujoco.mju_mat2Quat(quat1, R.ravel())
        w = np.zeros(3)
        mujoco.mju_subQuat(w, quat1, quat0)
        n = max(1, int(np.ceil(max(np.linalg.norm(p - p0) / step, np.linalg.norm(w) / rstep))))
        for i in range(1, n + 1):
            a = i / n
            quat = quat0.copy()
            mujoco.mju_quatIntegrate(quat, w, a)
            M = np.zeros(9)
            mujoco.mju_quat2Mat(M, quat)
            q, _, _ = self.ik(p0 + (p - p0) * a, M.reshape(3, 3), q, iters=40)
            goal = q + self.offset()
            d = goal - self.cmd
            mx = np.abs(d).max()
            if mx > 0.075:
                d *= 0.075 / mx
            self.cmd = self.cmd + d
            yield self.action()
            if abort is not None and abort():
                # freeze where the arm actually is (also cancels queued motion)
                self.cmd = np.array(self.obs["qpos"][:7], float)
                return True
        # finish off any clipped remainder
        goal = q + self.offset()
        while np.abs(goal - self.cmd).max() > 1e-6:
            self.cmd = self.cmd + np.clip(goal - self.cmd, -0.06, 0.06)
            yield self.action()
        return False

    def settle(self, extra=2, maxwait=40):
        """Hold until the command has been executed and the arm has stopped."""
        prev = None
        still = 0
        matched = 0
        for _ in range(maxwait):
            yield self.action()
            executed = (np.abs(np.array(self.obs["arm_target"]) - self.cmd).max() < 0.004
                        and abs(self.obs["closure"] - self.grip) < 0.02)
            q = np.array(self.obs["qpos"][:7])
            if executed:
                matched += 1
                if prev is not None and np.abs(q - prev).max() < 0.007:
                    still += 1
                else:
                    still = 0
                if still >= extra or matched > 12:
                    return
            prev = q

    def hold(self, n):
        for _ in range(n):
            yield self.action()

    def ramp_grip(self, value, n):
        g0 = self.grip
        for i in range(1, n + 1):
            self.grip = g0 + (value - g0) * i / n
            yield self.action()

    def travel(self, pa, R):
        """Cartesian move that stays above the cubes and bins until overhead."""
        p, Rn = self.fk(self.cmd - self.offset())
        high = self.table + 0.14
        if p[2] < high - 0.01 and np.linalg.norm(p[:2] - pa[:2]) > 0.03:
            yield from self.move_line(np.r_[p[:2], high], Rn, step=0.015)
        over = np.r_[pa[:2], max(pa[2], high)]
        yield from self.move_line(over, R, step=0.022, rstep=0.11)
        yield from self.move_line(pa, R, step=0.015)

    # ---------------- planning ----------------------------------
    def clearance(self, c, psi):
        """Distance from the other cubes to the footprint of the open hand."""
        x = np.array([np.cos(psi), np.sin(psi)])
        best = 1.0
        for name in self.obs["blocks"]:
            if name == self.target:
                continue
            o = self.cube(name)[:2]
            for s in np.linspace(-0.055, 0.075, 8):
                best = min(best, np.linalg.norm(c[:2] + s * x - o))
        return best

    def near_bin(self, c, R):
        """Fraction of the closing fingers' sweep that lies over a bin wall."""
        half = self.r.bin_inner_half_size + self.r.bin_wall_thickness + 0.008
        hit = 0
        pts = [c[:2] + s * R[:2, 0] + t * R[:2, 2] for s in (0.065, 0.08, 0.095) for t in (-0.03, 0.03)]
        for p in pts:
            if any(np.all(np.abs(p - np.array(b)) < half) for b in self.r.bin_xy.values()):
                hit += 1
        return hit / len(pts)

    def choose_grasp(self, c, yaw, variant=0):
        cands = []
        for k in range(-3, 4):
            psi = yaw + k * np.pi / 2
            psi = (psi + np.pi) % (2 * np.pi) - np.pi
            if not (np.radians(-60) <= psi <= np.radians(120)):
                continue
            if any(abs(psi - a[1]) < 0.01 for a in cands):
                continue
            R = rot_down(psi)
            p = self.grasp_point(c, R)
            q, ep, er = self.ik(p, R, self.home, iters=120)
            qa, epa, era = self.ik(p + [0, 0, 0.09], R, q, iters=80)
            margin = np.min(np.r_[qa - self.lo, self.hi - qa, q - self.lo, self.hi - q])
            cost = 200 * (ep + epa) + 3 * (er + era)
            cost += 0.3 * abs(psi - np.radians(20))
            cost += 20 * max(0.0, 0.055 - self.clearance(c, psi))
            cost += 0.5 * max(0.0, 0.15 - margin)
            cost += 1.5 * self.near_bin(c, R)
            cands.append((cost, psi, q, qa, R))
        cands.sort(key=lambda a: a[0])
        return cands[1 if variant and len(cands) > 1 else 0]

    def grasp_point(self, c, R):
        p = np.array([c[0], c[1], max(c[2], self.table + 0.022) + 0.008])
        if self.limp:
            # centre the cube between thumb and middle finger
            p = p + R[:, 2] * 0.014
        return p

    # ---------------- sensor calibration ------------------------
    def lowest_point(self, q):
        """Height of the lowest point of the open thumb."""
        self.d.qpos[:] = self.m.qpos0
        self.d.qpos[self.aj] = q
        self.d.qpos[self.hj] = [0, 0.25, 0, 0, 0, 0, 0]
        mujoco.mj_forward(self.m, self.d)
        low = 10.0
        for g in self.thumb_geoms:
            i = self.m.geom_dataid[g]
            a, n = self.m.mesh_vertadr[i], self.m.mesh_vertnum[i]
            v = self.m.mesh_vert[a:a + n] @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g]
            low = min(low, v[:, 2].min())
        return low

    def deviation(self, n=4):
        acc = np.zeros(7)
        for _ in range(n):
            yield self.action()
            acc += np.array(self.obs["qpos"][:7]) - np.array(self.obs["arm_target"])
        return np.abs(acc / n).max()

    def check_index(self):
        h = np.array(self.obs["qpos"][7:])
        i0, m0 = h[3], h[5]
        want = min(self.obs["closure"] / 0.5, 1.0) * 1.5
        if abs(i0 - want) > 0.3 and abs(i0 - m0) > 0.3:
            if not self.limp:
                log("index finger looks limp", np.round(h[3:], 2), round(want, 2))
            self.limp = True

    def probe(self):
        """Touch the table with the thumb to find the shoulder sensor error."""
        # x must stay large: with a sensor error the thumb lands 4 cm closer in,
        # and the table ends at x = 0.14
        spots = [np.array(p) for p in ((0.34, -0.18), (0.34, -0.15), (0.34, -0.21), (0.31, -0.30), (0.31, -0.11))]
        cubes = [self.cube(n)[:2] for n in self.obs["blocks"]]

        def free(p):
            # distance from the cubes to where the thumb may come down
            return min(np.linalg.norm(p + [s, 0] - c) for c in cubes for s in np.linspace(-0.09, -0.01, 6))

        spot = next((p for p in spots if free(p) > 0.055), None)
        if spot is None:
            spot = max(spots, key=free)
        log("probe spot", spot, round(float(free(spot)), 3))
        R = rot_down(0.0)
        q, _, _ = self.ik(np.r_[spot, self.table + 0.04], R, self.home, iters=150)
        # site height above the lowest point of the hand in this posture
        h = self.fk(q)[0][2] - self.lowest_point(q)
        # travel high (clear of cubes, bins and torso), then come down over the spot
        self.grip = 0.2
        yield from self.move_line(np.r_[spot, self.table + 0.20], R, step=0.022, rstep=0.11)
        yield from self.move_line(np.r_[spot, self.table + h + 0.05], R, step=0.018)
        yield from self.settle()
        yield from self.hold(2)
        self.check_index()
        self.grip = 0.0
        results = []
        found = None
        # touching early means the true hand is lower than believed (delta < 0)
        for gap, limit, value in ((0.011, 0.012, -SHIFT), (-0.009, 0.006, 0.0), (-0.056, 0.005, SHIFT)):
            # solve for the pose whose lowest point is exactly `gap` from the table
            z = self.table + h + gap
            qg = self.cmd - self.offset()
            for _ in range(3):
                qg, _, _ = self.ik(np.r_[spot, z], R, qg, iters=60)
                z += self.table + gap - self.lowest_point(qg)
            yield from self.move_joint(qg, speed=0.012)
            yield from self.settle()
            dev = yield from self.deviation()
            results.append(round(float(dev), 4))
            if dev > limit:
                found = value
                break
        self.delta = 0.0 if found is None else found
        log(f"t={self.obs['t']:.2f} probe: arm deflection {results} -> delta={np.degrees(self.delta):.0f}")
        p, Rn = self.fk(self.cmd - self.offset())
        yield from self.move_line(np.r_[p[:2], self.table + 0.14], Rn, step=0.02)

    # ---------------- task --------------------------------------
    def program(self):
        attempt = 0
        hyps = [0.0, SHIFT, -SHIFT]
        tried = []
        yield from self.probe()
        while True:
            if self.cube_in_bin():
                # nothing left to do but keep out of the way
                yield from self.retreat()
                yield from self.hold(20)
                if self.cube_in_bin():
                    yield from self.hold(10)
                continue
            c = self.cube()
            yaw = self.obs["blocks"][self.target]["yaw"]
            variant = attempt >= 2 and attempt % 2 == 0
            _, psi, q_g, q_above, R = self.choose_grasp(c, yaw, variant)
            log(f"t={self.obs['t']:.2f} attempt {attempt} delta={np.degrees(self.delta):.0f} "
                f"cube={np.round(c,3)} psi={np.degrees(psi):.0f} limp={self.limp}")
            attempt += 1
            # go above the cube. Pre-curled fingers reach less far forward but hang
            # lower, so next to a bin wall start open; retries vary the choice
            pre = 0.0 if self.near_bin(c, R) > 0 else PRE
            pre = [pre, PRE - pre, 0.22][(attempt - 1) % 3]
            self.grip = pre
            yield from self.travel(self.grasp_point(c, R) + [0, 0, 0.09], R)
            yield from self.settle()
            c = self.cube()
            pg = self.grasp_point(c, R)
            c0 = c.copy()
            self.history = []

            def bumped():
                self.history.append(np.array(self.obs["arm_target"], float))
                if np.linalg.norm(self.cube() - c0) > 0.02:
                    return True
                return self.blocked()

            hit = yield from self.move_line(pg + [0, 0, 0.035], R, step=0.012, abort=bumped)
            if not hit:
                hit = yield from self.move_line(pg, R, step=0.005, abort=bumped)
            yield from self.settle(extra=3)
            dev = np.array(self.obs["qpos"][:7]) - np.array(self.obs["arm_target"])
            if hit:
                log(f"t={self.obs['t']:.2f} contact on the way down: cube moved {np.round(self.cube()-c0,3)}")
            ok = False
            if not hit:
                yield from self.ramp_grip(1.0, 16)
                yield from self.settle()
                yield from self.hold(5)
                self.check_index_contact()
                # lift
                p_now, _ = self.fk(self.cmd - self.offset())
                zc = self.cube()[2]
                yield from self.move_line(p_now + [0, 0, 0.05], R, step=0.008)
                yield from self.settle()
                p_true = self.site_true()[0]
                if self.cube()[2] - zc > 0.025:
                    ok = True
                else:
                    log(f"t={self.obs['t']:.2f} grasp failed: cube z {self.cube()[2]:.3f} "
                        f"rel {np.round(self.cube()-p_true,3)} dev={np.round(dev,3)}")
            if ok:
                self.fit_delta()
                done = yield from self.place()
                if done:
                    continue
                log(f"t={self.obs['t']:.2f} lost the cube during transport, cube={np.round(self.cube(),3)}")
                continue
            # recover: open and rise
            tried.append(self.delta)
            fails = sum(1 for d in tried if d == self.delta)
            p_now, R_now = self.fk(self.cmd - self.offset())
            if self.grip > PRE:
                yield from self.ramp_grip(PRE, 8)
                yield from self.settle()
            yield from self.move_line(p_now + [0, 0, 0.06], R_now, step=0.012)
            yield from self.settle()
            # the probe was probably right; after repeated failures try another value
            if fails >= 3:
                left = [v for v in hyps if v not in tried]
                if not left:
                    tried = []
                    left = hyps
                self.delta = left[0]

    def check_index_contact(self):
        h = np.array(self.obs["qpos"][7:])
        # a healthy index is driven at least as far as the middle one would allow
        if self.grip > 0.9 and h[5] > 0.3 and h[3] < 0.15:
            self.limp = True

    def fit_delta(self):
        """Cross-check the sensor error with where the held cube really is."""
        q = np.array(self.obs["qpos"][:7])
        c = self.cube()
        off = HELD_OFFSET.copy()
        if self.limp:
            off[2] = -0.014
        costs = []
        for d in (0.0, SHIFT, -SHIFT):
            o = np.zeros(7)
            o[0] = d
            p, R = self.fk(q - o)
            costs.append((np.linalg.norm(p + R @ off - c), d))
        best = min(costs)
        current = [a for a, b in costs if b == self.delta][0]
        log("held-cube fit (cm, deg):", [(round(float(a) * 100, 1), int(round(np.degrees(b)))) for a, b in costs])
        if best[1] != self.delta and best[0] < current - 0.03:
            self.delta = best[1]
            log("switching delta to", np.degrees(self.delta))

    def place(self):
        bz = self.table + 0.14
        side = self.task["destination"]
        psis = [0.0, -0.4, 0.4, 0.8, -0.8] if side == "right" else [0.2, 0.0, -0.4, 0.6, -0.8]
        best = None
        for psi in psis:
            R = rot_down(psi)
            q, ep, er = self.ik(np.r_[self.bin, self.table + 0.08], R, self.cmd - self.offset(), iters=150)
            q2, ep2, er2 = self.ik(np.r_[self.bin, bz], R, q, iters=100)
            cost = ep + ep2 + 0.02 * (er + er2)
            if best is None or cost < best[0]:
                best = (cost, R)
            if cost < 0.004:
                break
        R = best[1]

        def lost():
            p = self.site_true()[0]
            return np.linalg.norm(self.cube() - p) > 0.11

        # rise to travel height, then cross over to the bin
        p_now, R_now = self.fk(self.cmd - self.offset())
        if p_now[2] < bz:
            yield from self.move_line(np.r_[p_now[:2], bz], R_now, step=0.012)
        rel = self.cube() - self.site_true()[0]
        rel = np.clip(rel, -0.04, 0.04)
        aim = np.r_[self.bin, bz] - np.r_[rel[:2], 0]
        if (yield from self.move_line(aim, R, step=0.014, abort=lost)):
            return False
        yield from self.settle()
        if lost() or self.cube()[2] < self.table + 0.06:
            return False
        # closed loop on the true cube position, then go down
        for height, iters in ((bz, 1), (self.table + 0.085, 2)):
            aim = np.r_[aim[:2], height]
            yield from self.move_line(aim, R, step=0.008)
            yield from self.settle()
            for _ in range(iters):
                err = self.bin - self.cube()[:2]
                if np.linalg.norm(err) < 0.009:
                    break
                aim = aim + np.r_[np.clip(err, -0.05, 0.05), 0]
                yield from self.move_line(aim, R, step=0.008)
                yield from self.settle()
            if np.linalg.norm(self.cube()[:2] - self.site_true()[0][:2]) > 0.09:
                return False
        log(f"t={self.obs['t']:.2f} releasing, cube={np.round(self.cube(),3)}")
        yield from self.ramp_grip(0.0, 10)
        yield from self.settle()
        yield from self.hold(4)
        yield from self.retreat()
        yield from self.hold(12)
        return True

    def retreat(self):
        self.grip = 0.0
        p_now, R_now = self.fk(self.cmd - self.offset())
        if p_now[2] < self.table + 0.17:
            yield from self.move_line(np.r_[p_now[:2], self.table + 0.18], R_now, step=0.012)
        yield from self.settle()

    # ---------------- entry point -------------------------------
    def act(self, obs):
        self.obs = obs
        if self.gen is None:
            self.cmd = np.array(obs["arm_target"], float)
            self.grip = float(obs["closure"])
            self.gen = self.program()
        return next(self.gen)
