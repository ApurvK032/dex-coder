"""Scripted pick-and-place for the right arm of the G1 with a Dex3 hand.

1. Probe: go above a free spot of the table (testing the fingers on the way) and lower
   the open hand until it touches. The measured joint angles at contact tell whether
   the shoulder-pitch sensor is off (the hand's lowest point must then be at table height).
   Contact is detected as a departure of the arm from a contact-free simulation of the
   executed targets.
2. Grasp from above, lift, check, carry over the bin, correct using the observed cube
   position, lower, release. Failed grasps are retried with small variations.
All waiting is on the *executed* targets, so command delay only slows things down.
"""
import copy

import numpy as np
import mujoco

TABLE_Z = 0.78
DT = 0.04
B8 = np.radians(8.0)


class Controller:
    home_ref = np.array([0.2, -0.6, -0.4, 0.1, -1.0, 0.0, 0.0])

    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.d2 = mujoco.MjData(self.m)
        for i, c in enumerate(("red", "green", "blue")):
            a = self.m.jnt_qposadr[self.m.body("block_" + c).jntadr[0]]
            self.d2.qpos[a:a + 7] = [2.0 + i, 2.0, 0.1, 1, 0, 0, 0]
        self.sid = self.m.site(robot.grasp_site).id
        self.lo = np.array(robot.arm_lower, float)
        self.hi = np.array(robot.arm_upper, float)
        self.aadr = np.array(robot.arm_qpos_adr)
        self.hadr = np.array(robot.hand_qpos_adr)
        self.dadr = np.array(robot.arm_dof_adr)
        self._init_hand_verts()
        self.b = 0.0               # shoulder-pitch sensor offset (reading - true)
        self.limp = {"thumb": False, "index": False, "middle": False}
        self.obs = None
        self.cmd = None            # last commanded arm target (sensor space)
        self.clos = 0.0
        self.gen = None

    # ------------------------------------------------------------ kinematics
    def _init_hand_verts(self):
        m = self.m
        self.hand_geoms = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if not (name.startswith("right_hand") or name.startswith("right_wrist_yaw")):
                continue
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                V = m.mesh_vert[a:a + n].copy()
            else:
                s = m.geom_size[g]
                V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
            self.hand_geoms.append((g, V))

    def fk(self, q, hand=None):
        d = self.d
        d.qpos[self.aadr] = q
        if hand is not None:
            d.qpos[self.hadr] = hand
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return d.site_xpos[self.sid].copy(), d.site_xmat[self.sid].reshape(3, 3).copy()

    def lowest_z(self, q, hand):
        self.fk(q, hand)
        z = 10.0
        for g, V in self.hand_geoms:
            M = self.d.geom_xmat[g].reshape(3, 3)
            z = min(z, (V @ M[2]).min() + self.d.geom_xpos[g][2])
        return z

    @staticmethod
    def Rdes(psi):
        """Palm down, fingers pointing along heading psi."""
        x = np.array([np.cos(psi), np.sin(psi), 0.0])
        y = np.array([0.0, 0.0, -1.0])
        return np.column_stack([x, y, np.cross(x, y)])

    def ik(self, pos, psi, q0, iters=60):
        q = q0.copy()
        R = self.Rdes(psi)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, M = self.fk(q)
            ep = pos - p
            er = 0.5 * sum(np.cross(M[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 0.01:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.dadr], 0.3 * jr[:, self.dadr]])
            e = np.r_[ep, 0.3 * er]
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.03 * (self.home_ref - q))
            n = np.abs(dq).max()
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q

    def collides(self, q):
        """Arm against torso / itself at configuration q."""
        d = self.d2
        d.qpos[self.aadr] = q
        mujoco.mj_forward(self.m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > -0.001:
                continue
            n = [self.m.body(self.m.geom_bodyid[g]).name for g in (c.geom1, c.geom2)]
            trunk = any(s.split("_")[0] in ("torso", "pelvis", "waist", "left") for s in n)
            if trunk and any(s.startswith("right_") for s in n):
                return True
        return False

    def route_cost(self, points, psi):
        """Dry run of straight moves through the points: IK error and self collisions."""
        keep = self.cmd.copy()
        cost = 0.0
        for p in points:
            p = np.array(p, float)
            p0, M = self.fk(self.cmd - self.off())
            path = self.path(p0, p, np.arctan2(M[1, 0], M[0, 0]), psi, 0.4)
            cost += sum(self.collides(q) for q in path[::2] + path[-1:])
            pe, M = self.fk(path[-1])
            err = np.linalg.norm(pe - p) + 0.05 * np.linalg.norm(M - self.Rdes(psi))
            cost += max(0.0, err - 0.004) * 500
            self.cmd = path[-1] + self.off()
        self.cmd = keep
        return cost

    # ------------------------------------------------------------ state
    def off(self):
        v = np.zeros(7)
        v[0] = self.b
        return v

    def q_true(self):
        return np.array(self.obs["qpos"][:7]) - self.off()

    def cube(self, c=None):
        return np.array(self.obs["blocks"][c or self.task["target"]]["pos"], float)

    def site_now(self):
        return self.fk(self.q_true(), np.array(self.obs["qpos"][7:14]))[0]

    def pose(self):
        """Position and heading of the grasp site at the commanded target."""
        p, M = self.fk(self.cmd - self.off())
        return p, np.arctan2(M[1, 0], M[0, 0])

    # ------------------------------------------------------------ primitives (generators)
    def step_cmd(self, q_sensor, closure):
        q_sensor = np.clip(q_sensor, self.lo, self.hi)
        self.cmd = self.cmd + np.clip(q_sensor - self.cmd, -0.079, 0.079)
        self.clos = float(closure)
        self.obs = yield np.r_[self.cmd, self.clos]

    def settle(self, max_t=1.2, tol=0.012):
        """Hold the last command until it has been executed and the arm has stopped."""
        goal = self.cmd.copy()
        clos = self.clos
        t_exec = None
        t0 = self.obs["t"]
        while True:
            yield from self.step_cmd(goal, clos)
            o = self.obs
            executed = (np.abs(np.array(o["arm_target"]) - goal).max() < 1e-4
                        and abs(o["closure"] - clos) < 1e-4)
            if executed and t_exec is None:
                t_exec = o["t"]
            if t_exec is not None:
                err = np.abs(np.array(o["qpos"][:7]) - goal).max()
                vel = np.abs(np.array(o["qvel"][:7])).max()
                if err < tol and vel < 0.08 and o["t"] - t_exec >= 0.08:
                    return
                if o["t"] - t_exec > max_t:
                    return
            if o["t"] - t0 > max_t + 1.0:
                return

    def path(self, p0, p1, psi0, psi1, speed):
        n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / (speed * DT))),
                int(np.ceil(abs(psi1 - psi0) / (1.8 * DT))))
        q = self.cmd - self.off()
        out = []
        for i in range(1, n + 1):
            s = i / n
            q = self.ik(p0 + (p1 - p0) * s, psi0 + (psi1 - psi0) * s, q, 20 if i < n else 80)
            out.append(q.copy())
        return out

    def move_line(self, p1, psi, closure=None, speed=0.2):
        closure = self.clos if closure is None else closure
        p0, psi0 = self.pose()
        for q in self.path(p0, np.array(p1, float), psi0, psi, speed):
            yield from self.step_cmd(q + self.off(), closure)

    def wait(self, n, closure=None):
        closure = self.clos if closure is None else closure
        goal = self.cmd.copy()
        for _ in range(n):
            yield from self.step_cmd(goal, closure)

    def ramp_closure(self, target, n):
        start = self.clos
        for i in range(1, n + 1):
            yield from self.step_cmd(self.cmd, start + (target - start) * i / n)

    # ------------------------------------------------------------ calibration
    def probe_spot(self):
        cubes = [self.cube(c)[:2] for c in ("red", "green", "blue")]
        tgt = self.cube()[:2]
        spots = []
        for x in (0.23, 0.26, 0.29):
            for y in np.arange(-0.42, 0.05, 0.02):
                p = np.array([x, y])
                for deg in (20, 45, 0, -20, 70):
                    psi = np.radians(deg)
                    ax = np.array([np.cos(psi), np.sin(psi)])
                    clear = min(min(np.linalg.norm(p + ax * s - c) for c in cubes)
                                for s in (-0.06, -0.03, 0.0, 0.04, 0.08))
                    near_bin = any(np.all(np.abs(q - np.array(bc)) < 0.085)
                                   for q in (p - 0.05 * ax, p, p + 0.12 * ax)
                                   for bc in self.r.bin_xy.values())
                    # a wrong shoulder sensor shifts the hand by about 3.5 cm along x
                    clear_x = min(np.linalg.norm(p + ax * s + [dx, 0.0] - c) for c in cubes
                                  for s in (-0.06, -0.03, 0.0, 0.04) for dx in (-0.035, 0.035))
                    # the thumb must land well inside the table even if the hand is 3.5 cm short
                    if clear < 0.085 or clear_x < 0.07 or near_bin or x - 0.06 * ax[0] < 0.195:
                        continue
                    cost = (np.linalg.norm(p - tgt) - 0.3 * min(clear, 0.12) - 0.3 * (x - 0.23)
                            + 0.001 * abs(deg - (15 if y < -0.2 else 45)))
                    spots.append((cost, x, y, psi))
        spots.sort()
        tried = []
        for cost, x, y, psi in spots:
            if any(abs(x - a) < 0.025 and abs(y - b) < 0.035 and psi == c for a, b, c in tried):
                continue
            tried.append((x, y, psi))
            if self.route_cost([[x, y, 0.93], [x, y, 0.866], [x, y, 0.75]], psi) < 0.3:
                q = self.ik(np.array([x, y, 0.8]), psi, self.cmd - self.off(), 120)
                if np.all(q > self.lo + 0.08) and np.all(q < self.hi - 0.08):
                    return np.array([x, y]), psi
            if len(tried) >= 10:
                break
        return np.array([0.25, -0.3 if tgt[1] > -0.2 else -0.1]), np.radians(20.0)

    def offset_from_contact(self, q_meas, hand, surface=TABLE_Z):
        """Shoulder-pitch offset that puts the hand's lowest point on the surface, or None."""
        def f(b):
            return self.lowest_z(q_meas - np.r_[b, np.zeros(6)], hand) - (surface - 0.001)
        lo_b, hi_b = -0.22, 0.22
        flo, fhi = f(lo_b), f(hi_b)
        if flo * fhi >= 0:
            return None
        for _ in range(25):
            mid = 0.5 * (lo_b + hi_b)
            fm = f(mid)
            if fm * flo > 0:
                lo_b, flo = mid, fm
            else:
                hi_b = mid
        return 0.5 * (lo_b + hi_b)

    def finger_check(self):
        """Fingers that do not follow a close command in free air are limp."""
        q = np.array(self.obs["qpos"][7:14])
        groups = {"thumb": ([1, 2], [0.25, 0.0], 0.1), "index": ([3, 4], [0.0, 0.0], 0.35),
                  "middle": ([5, 6], [0.0, 0.0], 0.35)}
        for k, (idx, start, need) in groups.items():
            self.limp[k] = bool(np.abs(q[idx] - np.array(start)).max() < need)

    def predictor(self):
        """A contact-free copy of the simulation, started from the current state."""
        mp = copy.copy(self.m)
        mp.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        dp = mujoco.MjData(mp)
        dp.qpos[:] = self.obs["kin"].qpos
        dp.qpos[self.aadr] = self.obs["qpos"][:7]
        dp.qpos[self.hadr] = self.obs["qpos"][7:14]
        dp.qvel[self.dadr] = self.obs["qvel"][:7]
        act = [mp.actuator(n).id for n in self.r.arm_joints]
        hact = [mp.actuator(n).id for n in self.r.hand_joints]
        dp.ctrl[hact] = [0, 0.25, 0, 0, 0, 0, 0]
        nsub = int(round(DT / mp.opt.timestep))

        def step():
            dp.ctrl[act] = self.obs["arm_target"]
            for _ in range(nsub):
                mujoco.mj_step(mp, dp)
            return np.array(dp.qpos[self.aadr])
        return step

    def calibrate(self):
        self.b = 0.0
        spot, psi = self.probe_spot()
        above = np.array([spot[0], spot[1], 0.93])
        hi = np.array([spot[0], spot[1], 0.866])
        low = np.array([spot[0], spot[1], 0.748])
        p0, psi0 = self.pose()
        traj = self.path(p0, above, psi0, psi, 0.35)
        keep = self.cmd.copy()
        self.cmd = traj[-1] + self.off()
        traj += self.path(above, hi, psi, psi, 0.2)
        self.cmd = keep
        # move above the probe spot, testing the fingers on the way
        checked = False
        high = 0
        i = 0
        while i < len(traj) or not checked:
            q = traj[min(i, len(traj) - 1)]
            i += 1
            yield from self.step_cmd(q + self.off(), 0.0 if checked else 0.8)
            high = high + 1 if self.obs["closure"] > 0.75 else 0
            if not checked and high >= 9:
                self.finger_check()
                checked = True
            if i > len(traj) + 40:
                break
        self.clos = 0.0
        yield from self.settle(0.6)
        for _ in range(20):          # the fingers must be at rest too
            if np.abs(np.array(self.obs["qvel"][7:14])).max() < 0.02:
                break
            yield from self.wait(1)
        yield from self.wait(3)
        # guarded descent until the hand touches the table
        down = self.path(hi, low, psi, psi, 0.035)
        predict = self.predictor()
        base = []
        onset = None
        est = None
        start = {c: self.cube(c) for c in ("red", "green", "blue")}
        for n, qd in enumerate(down):
            yield from self.step_cmd(qd + self.off(), 0.0)
            o = self.obs
            res = np.array(o["qpos"][:7]) - predict()
            sig = np.r_[res, np.array(o["qpos"][7:14])]
            if n < 8:
                base.append(sig)
                continue
            dev = np.abs(sig - np.mean(base, axis=0))
            dq, dh = dev[:7].max(), dev[7:].max()
            # onset = first departure; contact is confirmed only once it grows clearly
            if dq > 0.0022 or dh > 0.012:
                if onset is None:
                    onset = (self.q_true().copy(), np.array(o["qpos"][7:14]))
                if dq > 0.007 or dh > 0.04:
                    # if a cube got pushed, the hand is on that cube, not on the table
                    hit = [c for c in start if np.linalg.norm(self.cube(c) - start[c]) > 0.001]
                    surface = start[hit[0]][2] + 0.025 if hit else TABLE_Z
                    est = self.offset_from_contact(*onset, surface=surface)
                    if est is not None:
                        break
                    onset = None
            else:
                onset = None
        if est is not None:
            print("probe: offset estimate %.2f deg" % np.degrees(est))
            if abs(est) < 0.05:
                self.b = 0.0
            elif abs(abs(est) - B8) < 0.045:
                self.b = np.sign(est) * B8
            else:
                self.b = float(est)
        else:
            print("probe: no contact")
        print("limp:", [k for k, v in self.limp.items() if v], "b=%.1f deg" % np.degrees(self.b),
              "t=%.2f" % self.obs["t"])
        # back off (straight up)
        self.cmd = np.array(self.obs["arm_target"], float)
        p, ps = self.pose()
        yield from self.move_line([p[0], p[1], 0.91], ps, 0.0, speed=0.25)

    # ------------------------------------------------------------ task
    def lateral_offset(self):
        """Shift of the hand along its z axis so the working fingers face the cube."""
        if self.limp["index"] and not self.limp["middle"]:
            return 0.014
        if self.limp["middle"] and not self.limp["index"]:
            return -0.014
        return 0.0

    def grasp_point(self, c, psi, var):
        R = self.Rdes(psi)
        # cube sits at site coordinates (var0, -lateral) from the grasp site
        g = c - R[:, 0] * var[0] + R[:, 2] * (self.lateral_offset() + var[1])
        g[2] = c[2] + 0.009 + var[2]
        return g

    def choose_psi(self, c, yaw, var, rank=0):
        cands = []
        pref = np.radians(40 if c[1] > -0.22 else 15)
        for tilt in (0.0, 0.26, -0.26):
            for k in range(-4, 5):
                psi = yaw + k * np.pi / 2 + tilt
                psi = (psi + np.pi) % (2 * np.pi) - np.pi
                if not np.radians(-60) < psi < np.radians(105) or any(abs(psi - p) < 0.1 for _, p in cands):
                    continue
                cands.append((abs(psi - pref) + 3.0 * abs(tilt), psi))
        cands.sort()
        scored = []
        for base, psi in cands[:6]:
            g = self.grasp_point(c, psi, var)
            cost = base + self.route_cost([g + [0, 0, 0.115], g], psi)
            scored.append((cost, psi))
            if cost < 0.6 and rank == 0:
                break
        scored.sort()
        if rank and len(scored) > 1 and scored[1][0] < 3.0:
            return scored[1][1]
        return scored[0][1]

    def in_bin(self):
        c = self.cube()
        bx, by = self.r.bin_xy[self.task["destination"]]
        return abs(c[0] - bx) < 0.05 and abs(c[1] - by) < 0.05 and c[2] < 0.84

    def grasp(self, attempt):
        c = self.cube()
        yaw = self.obs["blocks"][self.task["target"]]["yaw"]
        # variations (along fingers, lateral, height) for retries
        var = [(0.008, 0, 0.0), (0.0, 0, -0.004), (0.018, 0, 0.0), (0.008, 0.012, 0.0),
               (0.008, -0.012, 0.0), (-0.008, 0, 0.004)][attempt % 6]
        cur, ps = self.pose()
        if cur[2] < 0.90:
            yield from self.move_line([cur[0], cur[1], 0.92], ps, 0.0, speed=0.25)
        psi = self.choose_psi(c, yaw, var, 1 if attempt % 4 == 3 else 0)
        g = self.grasp_point(c, psi, var)
        yield from self.move_line(g + [0, 0, 0.115], psi, 0.0, speed=0.3)
        yield from self.move_line(g + [0, 0, 0.06], psi, 0.0, speed=0.18)
        yield from self.move_line(g, psi, 0.0, speed=0.12)
        yield from self.settle(0.6, tol=0.006)
        yield from self.ramp_closure(1.0, 12)
        yield from self.settle(0.6)
        yield from self.wait(4)
        p, _ = self.pose()
        yield from self.move_line([p[0], p[1], 0.935], psi, 1.0, speed=0.18)
        yield from self.settle(0.6)

    def holding(self):
        c = self.cube()
        return c[2] > 0.85 and np.linalg.norm(c - self.site_now()) < 0.08

    def holding_low(self):
        return np.linalg.norm(self.cube() - self.site_now()) < 0.08

    def place(self):
        bx, by = self.r.bin_xy[self.task["destination"]]
        dest = np.array([bx, by])
        p, psi = self.pose()
        rel = self.cube() - p
        psi2 = np.radians(30.0 if self.task["destination"] == "left" else -10.0)
        rel2 = self.Rdes(psi2) @ (self.Rdes(psi).T @ rel)
        goal = np.array([bx - rel2[0], by - rel2[1], 0.935])
        yield from self.move_line(goal, psi2, 1.0, speed=0.28)
        yield from self.settle(0.8)
        if not self.holding():
            return False
        # visual servo of the cube over the bin, then lower it almost to the floor.
        # The cube is placed 1 cm toward the fingers so that the thumb clears the wall.
        aim = dest + 0.01 * self.Rdes(psi2)[:2, 0]
        for z in (0.866, 0.866, 0.816):
            err = aim - self.cube()[:2]
            p, _ = self.pose()
            dz = z - self.cube()[2]
            if z < 0.85:
                # straight down, applying the last horizontal correction on the way
                yield from self.move_line(p + [err[0], err[1], 0], psi2, 1.0, speed=0.08)
                p, _ = self.pose()
                yield from self.move_line(p + [0, 0, min(dz, 0.0)], psi2, 1.0, speed=0.1)
            elif np.linalg.norm(err) > 0.008 or abs(dz) > 0.012:
                yield from self.move_line(p + [err[0], err[1], min(dz, 0.0)], psi2, 1.0, speed=0.14)
            yield from self.settle(0.6, tol=0.006)
            if not self.holding_low():
                break
        yield from self.ramp_closure(0.0, 10)
        yield from self.settle(0.5)
        p, _ = self.pose()
        yield from self.move_line(p + [0, 0, 0.09], psi2, 0.0, speed=0.15)
        yield from self.wait(12)
        return self.in_bin()

    def run(self):
        yield from self.calibrate()
        attempt = 0
        while True:
            if self.in_bin():
                p, ps = self.pose()
                if p[2] < 0.93 or self.clos > 0:
                    yield from self.wait(6, 0.0)
                    yield from self.move_line([p[0], p[1], 0.95], ps, 0.0, speed=0.15)
                yield from self.wait(25, 0.0)
                continue
            yield from self.grasp(attempt)
            if self.holding():
                print("grasp ok attempt", attempt, "t=%.2f" % self.obs["t"],
                      "rel", np.round(self.cube() - self.site_now(), 3))
                ok = yield from self.place()
                print("placed", ok, "t=%.2f" % self.obs["t"], np.round(self.cube(), 3))
            else:
                print("grasp failed attempt", attempt, "t=%.2f" % self.obs["t"], np.round(self.cube(), 3))
                yield from self.ramp_closure(0.0, 8)
                yield from self.wait(3, 0.0)
                p, ps = self.pose()
                yield from self.move_line([p[0], p[1], 0.92], ps, 0.0, speed=0.15)
                if attempt == 1 and self.obs["t"] < 16.0:
                    # two misses: the calibration may be wrong, so measure it again
                    yield from self.calibrate()
            attempt += 1

    def act(self, obs):
        if self.gen is None:
            self.obs = obs
            self.cmd = np.array(obs["arm_target"], float)
            self.gen = self.run()
            return next(self.gen)
        self.obs_in = obs
        return self.gen.send(obs)
