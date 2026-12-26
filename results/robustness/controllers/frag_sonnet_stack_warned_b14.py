
"""Scripted pick-and-stack controller with online fault handling.

All internal kinematics work in "true" joint coordinates q_true = q_reported - self.off,
where self.off is the estimated shoulder-pitch sensor error (found by touching the table).
"""
import numpy as np
import mujoco

FINGER_JOINTS = {"thumb": [0, 1, 2], "index": [3, 4], "middle": [5, 6]}


def closure_targets(c):
    a = min(max(c, 0.0) / 0.5, 1.0)
    b = max((c - 0.5) / 0.5, 0.0)
    return np.array([0.0, 0.25 - 0.75 * b, -0.4 * b, 1.5 * a, 0.4 * a, 1.5 * a, 0.4 * a])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot_error(Rd, R):
    """Rotation vector (world frame) taking R to Rd."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (Rd @ R.T).flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def rodrigues(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def top_down(psi):
    """Grasp-site orientation: palm down, fingers pointing at heading psi."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


class Kin:
    def __init__(self, robot):
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site(robot.grasp_site).id
        self.qadr = np.array(robot.arm_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.lo = np.array(robot.arm_lower)
        self.hi = np.array(robot.arm_upper)
        self.home = np.array(robot.home_arm)
        # planning limits: beyond these the upper arm presses against the torso
        self.ik_lo, self.ik_hi = self.lo.copy(), self.hi.copy()
        self.ik_hi[1] = -0.1
        self.d.qpos[:] = self.m.qpos0
        # thumb-tip collision vertices, used for the table probe
        self.thumb_geoms = []
        for i in range(self.m.ngeom):
            body = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[i])
            if body and body.startswith("right_hand") and self.m.geom_contype[i] and self.m.geom_type[i] == 7:
                mid = self.m.geom_dataid[i]
                a, n = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
                self.thumb_geoms.append((i, np.array(self.m.mesh_vert[a:a + n])))

    def fk(self, q, hand=None):
        self.d.qpos[self.qadr] = q
        if hand is not None:
            self.d.qpos[self.hadr] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def lowest_hand_z(self, q, hand):
        self.fk(q, hand)
        z = 10.0
        for i, v in self.thumb_geoms:
            R = self.d.geom_xmat[i].reshape(3, 3)
            z = min(z, float((v @ R[2]).min() + self.d.geom_xpos[i][2]))
        return z

    def ik(self, p, R, seed, iters=60, frozen=None):
        q = np.clip(np.array(seed, float), self.ik_lo, self.ik_hi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            pc, Rc = self.fk(q)
            e = np.concatenate([p - pc, 0.3 * rot_error(R, Rc)])
            if np.linalg.norm(e) < 2e-4:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, self.dadr], 0.3 * jr[:, self.dadr]])
            if frozen is not None:
                J[:, frozen] = 0
            JJ = J @ J.T + 1e-5 * np.eye(6)
            Jp = J.T @ np.linalg.solve(JJ, np.eye(6))
            dq = Jp @ e
            null = np.eye(7) - Jp @ J
            dq += null @ (0.05 * (self.home - q))
            n = np.max(np.abs(dq))
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, self.ik_lo, self.ik_hi)
        pc, Rc = self.fk(q)
        return q, float(np.linalg.norm(p - pc)), float(np.linalg.norm(rot_error(R, Rc)))


class Controller:
    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        self.kin = Kin(robot)
        self.target = task["target"]
        self.dest = task["destination"]
        self.table = robot.table_height
        self.h = robot.block_half_size
        self.off = np.zeros(7)          # estimated joint sensor error (reported - true)
        self.q_cmd = None               # commanded arm pose, true coordinates
        self.clos = 0.0
        self.obs = None
        self.limp = set()
        self.failed_headings = []
        self.sent = []
        self.delay = 0
        self.gen = None
        self.verbose = True

    # ------------------------------------------------------------------ plumbing
    def act(self, obs):
        self.obs = obs
        if self.q_cmd is None:
            self.q_cmd = np.array(obs["arm_target"])
            self.gen = self.policy()
        self.estimate_delay()
        try:
            next(self.gen)
        except Exception as err:          # never let one bad step end the episode: start over
            self.log(f"recovering from {err!r}")
            self.gen = self.policy(probe=False)
        a = np.concatenate([np.clip(self.q_cmd + self.off, self.kin.lo, self.kin.hi), [self.clos]])
        self.sent.append(a)
        return a

    def estimate_delay(self):
        """Steps between sending a command and seeing it executed (from arm_target)."""
        if len(self.sent) < 3:
            return
        at = np.array(self.obs["arm_target"])
        hist = self.sent[-25:]
        err = [np.abs(h[:7] - at).max() for h in hist[::-1]]
        best = int(np.argmin(err))
        # only trust it while the command is changing quickly enough to tell steps apart
        if err[best] < 1e-6 and len(err) > best + 1 and err[best + 1] > 2e-3 and (best == 0 or err[best - 1] > 2e-3):
            if best != self.delay:
                self.log(f"command delay {best} steps")
            self.delay = best

    def log(self, msg):
        if self.verbose:
            print(f"[{self.obs['t']:.2f}] {msg}")

    def idle(self):
        while True:
            yield

    # ------------------------------------------------------------------ state
    def q_true(self):
        return np.array(self.obs["qpos"][:7]) - self.off

    def site_now(self):
        return self.kin.fk(self.q_true(), np.array(self.obs["qpos"][7:]))

    def block(self, c):
        return np.array(self.obs["blocks"][c]["pos"])

    # ------------------------------------------------------------------ motion
    def ramp_joints(self, q_goal, speed=1.5):
        q0 = self.q_cmd.copy()
        n = max(1, int(np.ceil(np.abs(q_goal - q0).max() / (speed * 0.04))))
        for i in range(1, n + 1):
            s = i / n
            self.q_cmd = q0 + (q_goal - q0) * s
            yield

    def ramp_cart(self, p, R, speed=0.25, wspeed=1.5):
        p0, R0 = self.kin.fk(self.q_cmd)
        w = rot_error(R, R0)
        n = max(1, int(np.ceil(max(np.linalg.norm(p - p0) / speed, np.linalg.norm(w) / wspeed) / 0.04)))
        for i in range(1, n + 1):
            s = i / n
            q, _, _ = self.kin.ik(p0 + (p - p0) * s, rodrigues(w * s) @ R0, self.q_cmd, iters=20)
            step = np.abs(q - self.q_cmd).max()
            if step > 0.078:
                yield from self.ramp_joints(q, 1.9)
            else:
                self.q_cmd = q
                yield

    def transit(self, p, R, speed=1.6):
        """Free-space move: joint interpolation if it stays high enough, else Cartesian."""
        q, e, _ = self.kin.ik(p, R, self.q_cmd, iters=200)
        if e > 0.005:
            q2, e2, _ = self.kin.ik(p, R, self.kin.home, iters=200)
            if e2 < e:
                q = q2
        p0, R0 = self.kin.fk(self.q_cmd)
        floor = min(p0[2], p[2]) - 0.015
        if all(self.kin.fk(self.q_cmd + (q - self.q_cmd) * s)[0][2] > floor for s in np.linspace(0.1, 0.9, 9)):
            yield from self.ramp_joints(q, speed)
        else:
            yield from self.ramp_cart(p, R, 0.3, 2.0)

    def settle(self, tol=0.006, max_s=1.2, extra=1):
        """Hold until the last command has been executed and the arm has stopped."""
        n = int(max_s / 0.04) + self.delay
        for i in range(n):
            yield
            want = np.clip(self.q_cmd + self.off, self.kin.lo, self.kin.hi)
            if (np.abs(np.array(self.obs["arm_target"]) - want).max() < 1e-3
                    and np.abs(np.array(self.obs["qpos"][:7]) - want).max() < tol
                    and np.abs(np.array(self.obs["qvel"][:7])).max() < 0.08):
                break
        for _ in range(extra):
            yield

    def wait(self, seconds):
        for _ in range(int(round(seconds / 0.04))):
            yield

    def set_closure(self, c, seconds):
        c0 = self.clos
        n = max(1, int(round(seconds / 0.04)))
        for i in range(1, n + 1):
            self.clos = c0 + (c - c0) * i / n
            yield
        for _ in range(self.delay):
            yield

    # ------------------------------------------------------------------ faults
    def check_fingers(self):
        """Curl the fingers a little in free air and see which ones do not follow."""
        self.clos = 0.2
        for _ in range(40):            # commands may be late: wait until this one is executed
            yield
            if abs(self.obs["closure"] - 0.2) < 1e-3:
                break
        for _ in range(7):
            yield
        q = np.array(self.obs["qpos"][7:])
        want = closure_targets(0.2)
        for name in ("index", "middle"):
            j = FINGER_JOINTS[name]
            if np.abs(q[j] - want[j]).max() > 0.25:
                self.limp.add(name)
        self.clos = 0.0
        if self.limp:
            self.log(f"limp fingers {self.limp}")

    def probe_table(self):
        """Touch the table with the thumb to measure the shoulder-pitch sensor error."""
        psi = -0.35
        R = top_down(psi)
        spot = np.array([0.215, -0.425, 0.0])
        start = spot + [0, 0, self.table + 0.11]
        q, ep, _ = self.kin.ik(start, R, self.kin.home, iters=200)
        check = self.check_fingers()
        # move and test the fingers at the same time
        move = self.ramp_joints(q, 1.6)
        moving, checking = True, True
        while moving or checking:
            if moving:
                moving = next(move, "end") != "end"
            if checking:
                checking = next(check, "end") != "end"
            if moving or checking:
                yield
        yield from self.settle(max_s=0.6, extra=0)

        speed = 0.09 if self.delay <= 2 else 0.065
        z = start[2]
        thumb_want = closure_targets(0.0)[:3]
        hits = 0
        contact = None
        base = None
        while z > self.table - 0.09:
            z -= speed * 0.04
            self.q_cmd, _, _ = self.kin.ik(np.array([spot[0], spot[1], z]), R, self.q_cmd, iters=20)
            yield
            at = np.array(self.obs["arm_target"]) - self.off
            qp = self.q_true()
            z_t = self.kin.fk(at)[0][2]
            z_m = self.kin.fk(qp)[0][2]
            lag = z_m - z_t
            thumb_dev = np.abs(np.array(self.obs["qpos"][7:10]) - thumb_want).max()
            if base is None and z < start[2] - 0.02:
                base = thumb_dev
            if lag > 0.007 or (base is not None and thumb_dev > base + 0.012):
                hits += 1
                if hits >= 2:
                    contact = (qp.copy(), np.array(self.obs["qpos"][7:]))
                    break
            else:
                hits = 0
        if contact is None:
            self.log("probe: no contact")
            yield
            return
        # stop pushing at once
        self.q_cmd = contact[0].copy()
        self.apply_probe(*contact)
        yield

    def apply_probe(self, q_contact, hand):
        """Solve for the shoulder-pitch error that puts the thumb on the table."""
        def height(delta):
            q = q_contact.copy()
            q[0] -= delta
            return self.kin.lowest_hand_z(q, hand) - (self.table - 0.001)

        grid = np.linspace(-0.25, 0.25, 101)
        vals = np.array([abs(height(d)) for d in grid])
        delta = float(grid[np.argmin(vals)])
        eight = np.deg2rad(8.0)
        if abs(delta) < 0.055:
            est = 0.0
        elif abs(abs(delta) - eight) < 0.055:
            est = float(np.sign(delta) * eight)
        else:
            est = delta
        self.log(f"probe: shoulder error estimate {np.rad2deg(delta):.1f} deg -> using {np.rad2deg(est):.1f}")
        if est != 0.0:
            shift = np.zeros(7)
            shift[0] = est
            self.off = self.off + shift
            # keep the physical command unchanged while re-labelling it
            self.q_cmd = self.q_cmd - shift

    # ------------------------------------------------------------------ grasp
    def grasp_local(self):
        """Where the cube centre should sit in the grasp-site frame."""
        z = 0.0
        if "index" in self.limp and "middle" not in self.limp:
            z = -0.012
        elif "middle" in self.limp and "index" not in self.limp:
            z = 0.012
        return np.array([0.0, 0.005, z])

    def reach_cost(self, points, R, seed):
        """IK cost of a list of poses sharing one orientation."""
        total, q = 0.0, seed
        for p in points:
            q1, e, r = self.kin.ik(p, R, q, iters=100)
            if e > 0.005 or r > 0.05:
                q2, e2, r2 = self.kin.ik(p, R, self.kin.home, iters=150)
                if e2 + 0.1 * r2 < e + 0.1 * r:
                    q1, e, r = q2, e2, r2
            q = q1
            total += 40 * e + 3 * r
        return total

    def choose_heading(self, cube):
        """Hand heading for grasping: aligned with a cube face, reachable, clear of neighbours."""
        yaw = self.obs["blocks"][cube]["yaw"]
        pos = self.block(cube)
        others = [self.block(c) for c in self.obs["blocks"] if c != cube]
        cands = []
        for k in range(4):
            for tweak in (0.0, -0.21, 0.21):
                psi = wrap(yaw + k * np.pi / 2 + tweak)
                if not -1.6 < psi < 1.9:
                    continue
                R = top_down(psi)
                hit = 0.0
                for o in others:
                    if o[2] > self.table + 0.06:
                        continue
                    rel = o - pos
                    u, v = rel @ R[:, 0], rel @ R[:, 2]
                    for (u0, u1, v0, v1, w) in ((-0.064, -0.034, -0.015, 0.015, 1.0),
                                                (0.03, 0.09, -0.044, 0.044, 0.5)):
                        du = max(u0 - u, 0, u - u1)
                        dv = max(v0 - v, 0, v - v1)
                        hit += w * max(0.0, 0.037 - np.hypot(du, dv)) * 100
                # open fingers reach far forward and low while curling: keep them out of the bin walls
                for bxy in self.robot.bin_xy.values():
                    for u, v in ((0.05, -0.03), (0.05, 0.03), (0.085, -0.03), (0.085, 0.03)):
                        w = pos + u * R[:, 0] + v * R[:, 2]
                        inside = 0.068 - max(abs(w[0] - bxy[0]), abs(w[1] - bxy[1]))
                        if inside > 0:
                            hit += 0.6 + 10 * min(inside, 0.03)
                for psi_bad in self.failed_headings:
                    hit += max(0.0, 0.8 - 2 * abs(wrap(psi - psi_bad)))
                cost = hit + 0.25 * abs(wrap(psi - 0.1)) + 2.0 * abs(tweak)
                cands.append((cost, psi, hit))
        cands.sort()
        best = None
        for cost, psi, hit in cands:
            if best is not None and cost >= best[0]:
                break
            R = top_down(psi)
            sp = pos - R @ self.grasp_local()
            reach = self.reach_cost([sp, sp + [0, 0, 0.09]], R, self.kin.home)
            if best is None or cost + reach < best[0]:
                best = (cost + reach, psi, reach, hit)
        self.log(f"heading {np.rad2deg(best[1]):.0f} deg (reach {best[2]:.2f}, clash {best[3]:.2f})")
        return best[1]

    def choose_place_heading(self, psi0, local):
        """Heading for setting the cube down; it need not match the grasp heading."""
        dest = self.block(self.dest)
        best = None
        cands = [psi0] + list(np.deg2rad([-60, -45, -30, -15, 0, 15, 30, 45, 60, 90]))
        cands.sort(key=lambda a: abs(wrap(a - psi0)))
        for psi in cands:
            cost = 0.2 * abs(wrap(psi - psi0)) + 0.1 * abs(wrap(psi - 0.1))
            if best is not None and cost >= best[0]:
                continue
            R = top_down(psi)
            sp = dest + [0, 0, 2 * self.h] - R @ local
            reach = self.reach_cost([sp, sp + [0, 0, 0.045]], R, self.q_cmd)
            if best is None or cost + reach < best[0]:
                best = (cost + reach, psi, reach)
        self.log(f"place heading {np.rad2deg(best[1]):.0f} deg (reach {best[2]:.2f})")
        return best[1]

    def pick(self, attempt):
        cube = self.target
        psi = self.choose_heading(cube)
        R = top_down(psi)
        nudges = [(0, 0, 0), (0, 0, -0.008), (0.015, 0, -0.008), (-0.015, 0, -0.008),
                  (0, 0.015, -0.008), (0, -0.015, -0.008)]
        nudge = np.array(nudges[attempt % len(nudges)], float)
        pos = self.block(cube)
        sp = pos - R @ self.grasp_local() + R[:, [0, 2, 1]] @ nudge * [1, 1, 0]
        sp[2] = pos[2] + 0.013 + nudge[2]        # a little high: two fingers both bite, cube stays level
        above = sp + [0, 0, 0.09]
        p_now, _ = self.kin.fk(self.q_cmd)
        yield from self.set_closure(0.0, 0.08)
        high = max(above[2], self.table + 0.14)
        if p_now[2] < high - 0.02:
            yield from self.ramp_cart(np.array([p_now[0], p_now[1], high]), self.kin.fk(self.q_cmd)[1], 0.25)
        yield from self.transit(above, R)
        yield from self.settle(max_s=0.4, extra=0)
        pos2 = self.block(cube)
        sp[:2] += (pos2 - pos)[:2]
        yield from self.ramp_cart(sp + [0, 0, 0.035], R, 0.2)
        yield from self.ramp_cart(sp, R, 0.1)
        yield from self.settle(max_s=0.5)
        yield from self.set_closure(1.0, 0.6)
        yield from self.wait(0.2)
        p_s, R_s = self.kin.fk(self.q_cmd)
        lift_z = max(self.block(self.dest)[2] + 0.11, self.table + 0.14)
        yield from self.ramp_cart(np.array([p_s[0], p_s[1], p_s[2] + 0.04]), R, 0.1)
        yield from self.ramp_cart(np.array([p_s[0], p_s[1], lift_z]), R, 0.25)
        yield from self.settle(max_s=0.5)
        held = self.holding()
        tilt = self.cube_tilt()
        self.log(f"grasp {'ok' if held else 'FAILED'}: cube {self.block(cube).round(3)} tilt {np.rad2deg(tilt):.0f}")
        if held and tilt > (0.6 if self.limp else 0.22) and attempt < 2 and self.obs["t"] < 11.0:
            # a crooked grip makes a crooked stack: put it back and take it again
            p_s, _ = self.kin.fk(self.q_cmd)
            yield from self.ramp_cart(np.array([p_s[0], p_s[1], sp[2] + 0.003]), R, 0.2)
            yield from self.settle(max_s=0.5)
            yield from self.set_closure(0.0, 0.4)
            held = False
        return held, psi

    def holding(self):
        p, R = self.site_now()
        cube = self.block(self.target)
        return cube[2] > self.table + 0.06 and np.linalg.norm(cube - p) < 0.09

    # ------------------------------------------------------------------ place
    def cube_rot(self):
        M = np.zeros(9)
        mujoco.mju_quat2Mat(M, np.array(self.obs["blocks"][self.target]["quat"], float))
        return M.reshape(3, 3)

    def level(self, R, R_base=None):
        """Tilt the desired hand orientation R so the held cube ends up with a face down."""
        _, Rm = self.site_now()
        M = R @ Rm.T @ self.cube_rot()          # predicted cube orientation at R
        j = int(np.argmax(np.abs(M[2])))
        n = M[:, j] * np.sign(M[2, j])
        axis = np.array([n[1], -n[0], 0.0])     # n x z
        s = np.linalg.norm(axis)
        ang = min(np.arccos(np.clip(n[2], -1, 1)), 0.7)
        if s < 1e-6 or ang < 0.04:
            return R
        R_new = rodrigues(axis / s * ang) @ R
        if R_base is not None:
            # a cube swinging freely in the grip does not follow the hand: bound the total tilt
            dev = rot_error(R_new, R_base)
            if np.linalg.norm(dev) > 0.6:
                R_new = rodrigues(dev * 0.6 / np.linalg.norm(dev)) @ R_base
        return R_new

    def cube_tilt(self):
        return float(np.arccos(np.clip(np.abs(self.cube_rot()[2]).max(), 0, 1)))

    def place(self, psi0):
        cube, dest = self.target, self.dest
        p, Rm = self.site_now()
        local = Rm.T @ (self.block(cube) - p)          # cube centre in hand frame
        R0 = top_down(self.choose_place_heading(psi0, local))
        R = R0
        offset = R @ local
        d = self.block(dest)
        top = d + [0, 0, 2 * self.h]
        p_now, _ = self.kin.fk(self.q_cmd)
        travel_z = max(p_now[2], top[2] - offset[2] + 0.045)
        bias = np.zeros(3)

        yield from self.ramp_cart(np.array([top[0] - offset[0], top[1] - offset[1], travel_z]), R, 0.25)
        for height, tol, iters, speed in ((0.035, 0.006, 3, 0.12), (0.010, 0.004, 3, 0.06)):
            if self.delay > 2 and height > 0.02:   # every look costs 0.4 s: skip the fine pass up high
                tol, iters = 0.012, 2
            for it in range(iters):
                if not self.holding():
                    self.log("lost the cube while carrying")
                    return False
                d = self.block(dest)
                top = d + [0, 0, 2 * self.h]
                goal = top + [0, 0, height]
                cur = self.block(cube)
                err = goal - cur
                if it > 0 and np.linalg.norm(err[:2]) < tol and abs(err[2]) < 0.008:
                    break
                p, Rm = self.site_now()
                # keep the cube flat: re-aim the hand, allowing for the cube swinging in the grip
                _, R_now = self.kin.fk(self.q_cmd)
                local = Rm.T @ (cur - p)
                p_c = self.kin.fk(self.q_cmd)[0]
                options = [R_now, R0]
                if self.cube_tilt() > 0.1:
                    options.insert(0, self.level(R_now, R0))
                for R in options:      # first orientation that the arm can actually reach
                    target = goal - R @ local if it == 0 else p_c + err + (R_now - R) @ local
                    _, e_p, e_r = self.kin.ik(target, R, self.q_cmd)
                    if e_p < 0.008 and e_r < 0.12:
                        break
                if e_p > 0.02:          # stuck in a bad arm posture: re-plan from the home posture
                    q_alt, e_alt, _ = self.kin.ik(target, R, self.kin.home, iters=200)
                    if e_alt < e_p:
                        yield from self.ramp_joints(q_alt, 0.8)
                yield from self.ramp_cart(target, R, speed, 0.8)
                yield from self.settle(max_s=0.6)
        # final descent onto the cube
        err = self.block(dest) + [0, 0, 2 * self.h] - self.block(cube)
        self.log(f"before descent err {err.round(4)} tilt {np.rad2deg(self.cube_tilt()):.0f}")
        p_c, R = self.kin.fk(self.q_cmd)
        target = p_c + err + [0, 0, -0.003]
        yield from self.ramp_cart(target, R, 0.04)
        yield from self.settle(max_s=0.6, extra=2)
        err = self.block(dest) + [0, 0, 2 * self.h] - self.block(cube)
        self.log(f"releasing, err {err.round(4)} tilt {np.rad2deg(self.cube_tilt()):.0f}")
        yield from self.set_closure(0.0, 0.4)
        yield from self.wait(0.2)
        p, _ = self.kin.fk(self.q_cmd)
        yield from self.ramp_cart(p + [0, 0, 0.04], R, 0.08)
        yield from self.ramp_cart(p + [0, 0, 0.10], R, 0.2)
        yield from self.wait(0.8)
        return True

    def stacked(self):
        a, b = self.block(self.target), self.block(self.dest)
        return np.linalg.norm((a - b)[:2]) < 0.019 and abs(a[2] - b[2] - 2 * self.h) < 0.009

    # ------------------------------------------------------------------ policy
    def policy(self, probe=True):
        if probe:
            yield from self.probe_table()
        p, R = self.kin.fk(self.q_cmd)
        yield from self.ramp_cart(np.array([p[0], p[1], self.table + 0.14]), R, 0.25)
        attempt = 0
        while True:
            if self.stacked():
                yield from self.wait(0.5)
                if self.stacked():
                    yield
                    continue
            held, psi = yield from self.pick(attempt)
            if not held:
                self.failed_headings.append(psi)
                attempt += 1
                yield from self.set_closure(0.0, 0.3)
                continue
            yield from self.place(psi)
