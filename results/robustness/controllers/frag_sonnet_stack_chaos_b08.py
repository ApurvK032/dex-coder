import numpy as np
import mujoco

DT = 0.04
PRE = 0.34  # closure while approaching a cube (fingers reach less far, clear of bins)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def smooth(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def rodrigues(v):
    """Rotation matrix for the rotation vector v."""
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    x, y, z = v / a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def top_down(yaw):
    """Grasp-site frame: x horizontal at angle yaw, y (out of palm) down."""
    c, s = np.cos(yaw), np.sin(yaw)
    x = np.array([c, s, 0.0])
    y = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, y, np.cross(x, y)])


class Controller:
    def __init__(self, robot, task):
        self.robot = robot
        self.task = task
        m = robot.model
        self.m = m
        self.d = mujoco.MjData(m)
        self.site = m.site(robot.grasp_site).id
        self.adr = np.asarray(robot.arm_qpos_adr)
        self.dof = np.asarray(robot.arm_dof_adr)
        self.lo = np.asarray(robot.arm_lower, float)
        self.hi = np.asarray(robot.arm_upper, float)
        self.home = np.asarray(robot.home_arm, float)
        self.posture = self.home.copy()
        self.obs = None
        self.err = np.zeros(7)      # joint sensor offset (reported - true)
        self.corr = np.zeros(7)     # servo droop correction
        self.q = self.home.copy()   # desired true joint angles
        _, R = self.fk(self.q)
        self.yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        self.tilt = np.zeros(3)     # extra hand rotation that keeps a held cube level
        self.closure = 0.0
        self.limp = {"index": False, "middle": False}
        self.hist = []
        self.gen = None

        torso = ("torso_link", "waist_yaw_link", "waist_roll_link", "pelvis",
                 "right_hip_pitch_link", "right_hip_roll_link")
        first = m.body("right_shoulder_yaw_link").id
        last = m.body("right_hand_index_1_link").id
        self.torso_geoms = [i for i in range(m.ngeom)
                            if m.geom_contype[i] and m.body(int(m.geom_bodyid[i])).name in torso]
        self.arm_geoms = [i for i in range(m.ngeom)
                          if m.geom_contype[i] and first <= m.geom_bodyid[i] <= last]
        wrist = m.body("right_wrist_roll_link").id
        self.hand_geoms = [i for i in self.arm_geoms if m.geom_bodyid[i] >= wrist]
        self.bin_geoms = [i for i in range(m.ngeom)
                          if m.body(int(m.geom_bodyid[i])).name.startswith("bin_")]
        self.cube_geoms, self.cube_adr = {}, {}
        for c in ("red", "green", "blue"):
            b = m.body("block_" + c).id
            self.cube_geoms[c] = [i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_contype[i]]
            self.cube_adr[c] = int(m.jnt_qposadr[m.body_jntadr[b]])

    # ------------------------------------------------------------------ basics
    def act(self, obs):
        self.obs = obs
        self.hist.append({c: (np.array(b["pos"], float), float(b["yaw"]), np.array(b["quat"], float))
                          for c, b in obs["blocks"].items()})
        if len(self.hist) > 50:
            self.hist.pop(0)
        if self.gen is None:
            diff = np.asarray(obs["qpos"][:7], float) - self.home
            self.err = np.where(np.abs(diff) > 0.04, diff, 0.0)
            if np.any(self.err):
                print("joint sensor offset", np.round(self.err, 3))
            self.gen = self._run()
        try:
            return next(self.gen)
        except StopIteration:
            return self._action()
        except Exception as ex:  # never let a planning problem end the episode
            print("error", repr(ex))
            self.gen = self._run()
            return self._action()

    def _action(self):
        cmd = self.q + self.err + self.corr
        return np.append(np.clip(cmd, self.lo, self.hi), self.closure)

    def block(self, color, n=5):
        """Median position and mean yaw (mod 90 deg) of a cube over recent steps."""
        h = self.hist[-n:]
        pos = np.median(np.array([x[color][0] for x in h]), axis=0)
        yaws = np.array([x[color][1] for x in h])
        yaw = np.angle(np.mean(np.exp(4j * yaws))) / 4
        return pos, float(yaw)

    def up_axis(self, color):
        """World direction of the cube face that points most upwards."""
        n = np.zeros(3)
        for x in self.hist[-4:]:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, x[color][2] / np.linalg.norm(x[color][2]))
            R = R.reshape(3, 3)
            i = int(np.argmax(np.abs(R[2])))
            n += R[:, i] * np.sign(R[2, i])
        return n / np.linalg.norm(n)

    # ------------------------------------------------------------------ kinematics
    def fk(self, q):
        self.d.qpos[self.adr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, pos, R, q0, iters=60, rot_w=0.25):
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        lo = np.maximum(self.lo + 0.02, self.lo - self.err)
        hi = np.minimum(self.hi - 0.02, self.hi - self.err)
        hi[1] = min(hi[1], -0.1)  # keep the elbow out, away from the body
        q = np.clip(q0, lo, hi)
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 5e-4 and np.linalg.norm(er) < 5e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, self.dof], rot_w * jr[:, self.dof]])
            e = np.concatenate([ep, rot_w * er])
            Ji = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.05 * (self.posture - q))
            n = np.max(np.abs(dq))
            if n > 0.2:
                dq *= 0.2 / n
            q = np.clip(q + dq, lo, hi)
        p, Rc = self.fk(q)
        ep = np.linalg.norm(pos - p)
        er = np.linalg.norm(0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3)))
        return q, ep, er

    def measured_pose(self):
        q = np.asarray(self.obs["qpos"][:7], float) - self.err
        return self.fk(q)

    def cmd_pos(self):
        return self.fk(self.q)[0]

    # ------------------------------------------------------------------ motion primitives
    def move(self, pos, yaw, speed=0.25, min_time=0.2):
        p0 = self.cmd_pos()
        yaw0, dyaw = self.yaw, wrap(yaw - self.yaw)
        T = max(np.linalg.norm(pos - p0) / speed, abs(dyaw) / 1.5, min_time)
        n = max(1, int(np.ceil(T / DT)))
        for k in range(1, n + 1):
            s = smooth(k / n)
            self.yaw = wrap(yaw0 + s * dyaw)
            R = rodrigues(self.tilt) @ top_down(self.yaw)
            q, _, _ = self.ik(p0 + s * (pos - p0), R, self.q, iters=15)
            self.q = self.q + np.clip(q - self.q, -0.075, 0.075)
            yield self._action()
        q_end, _, _ = self.ik(pos, rodrigues(self.tilt) @ top_down(yaw), self.q)
        while np.max(np.abs(q_end - self.q)) > 1e-6:
            self.q = self.q + np.clip(q_end - self.q, -0.075, 0.075)
            yield self._action()

    def transport(self, pos, yaw, speed=0.3):
        """Carry to pos through a few IK way-points, checked so the path does not sag."""
        q0, p0 = self.q.copy(), self.cmd_pos()
        yaw0, dyaw = self.yaw, wrap(yaw - self.yaw)
        keep = self.posture
        q_goal, _, _ = self.ik(pos, rodrigues(self.tilt) @ top_down(yaw), keep, iters=150)
        floor = min(p0[2], pos[2]) - 0.015
        best = None
        for bump in (0.0, 0.03, 0.06, 0.09):
            pts = [q0]
            for s in (0.25, 0.5, 0.75):
                self.posture = q0 + s * (q_goal - q0)
                p = p0 + s * (pos - p0) + np.array([0, 0, bump * np.sin(np.pi * s)])
                R = rodrigues(self.tilt) @ top_down(yaw0 + s * dyaw)
                pts.append(self.ik(p, R, self.posture, iters=100)[0])
            pts.append(q_goal)
            low, clear = 9.0, 9.0
            for u, v in zip(pts[:-1], pts[1:]):
                for s in (0.33, 0.67, 1.0):
                    q = u + s * (v - u)
                    low = min(low, self.fk(q)[0][2])
                    clear = min(clear, self.clearance(q))
            score = min(low - floor, 0.0) + min(clear - 0.004, 0.0)
            if best is None or score > best[0] + 1e-6:
                best = (score, pts)
            if score >= 0.0:
                break
        self.posture = keep
        pts = best[1]
        times = [0.0]
        for u, v in zip(pts[:-1], pts[1:]):
            dist = np.linalg.norm(self.fk(v)[0] - self.fk(u)[0])
            times.append(times[-1] + max(dist / speed, np.max(np.abs(v - u)) / 1.3, 1e-3))
        n = max(1, int(np.ceil(max(times[-1], 0.2) * 1.15 / DT)))
        for k in range(1, n + 1):
            u = k / n
            t = (0.5 * u + 0.5 * smooth(u)) * times[-1]
            q = np.array([np.interp(t, times, [p[j] for p in pts]) for j in range(7)])
            self.q = self.q + np.clip(q - self.q, -0.075, 0.075)
            yield self._action()
        while np.max(np.abs(q_goal - self.q)) > 1e-6:
            self.q = self.q + np.clip(q_goal - self.q, -0.075, 0.075)
            yield self._action()
        self.yaw = yaw

    def settle(self, extra=2, max_steps=30, correct=True):
        """Wait until the last command has been executed and the arm has stopped."""
        for _attempt in range(2):
            cmd = self._action()[:7]
            stable = arrived = 0
            recent = []
            for _ in range(max_steps):
                yield self._action()
                done = np.max(np.abs(np.asarray(self.obs["arm_target"]) - cmd)) < 3e-3
                arrived = arrived + 1 if done else 0
                recent = (recent + [np.asarray(self.obs["qpos"][:7], float)])[-3:]
                slow = np.max(np.abs(np.asarray(self.obs["qvel"][:7]))) < 0.08
                still = len(recent) > 1 and np.max(np.abs(recent[-1] - recent[-2])) < 0.006
                # (arrived > 8 covers noisy sensors that never look perfectly still)
                stable = stable + 1 if (done and (slow or still or arrived > 8)) else 0
                if stable >= extra:
                    break
            if not correct:
                return
            droop = self.q + self.err - np.mean(recent, axis=0)
            if np.max(np.abs(droop)) < 0.008:
                return
            self.corr = np.clip(self.corr + droop, -0.15, 0.15)

    def set_closure(self, target, ramp=10, hold=8):
        c0 = self.closure
        for k in range(1, ramp + 1):
            self.closure = c0 + (target - c0) * k / ramp
            yield self._action()
        for _ in range(30):
            if abs(self.obs["closure"] - target) < 1e-3:
                break
            yield self._action()
        for _ in range(hold):
            yield self._action()

    # ------------------------------------------------------------------ planning
    def clearance(self, q):
        """Smallest distance between the arm and the body (m, capped at 5 cm)."""
        self.fk(q)
        ft = np.zeros(6)
        return min(mujoco.mj_geomDistance(self.m, self.d, a, b, 0.05, ft)
                   for a in self.arm_geoms for b in self.torso_geoms)

    def pose_cost(self, xy, yaw, heights):
        """How bad it is to put the grasp site at xy (at these heights) with this yaw."""
        keep, self.posture = self.posture, self.home
        pref = np.clip(0.3 + 3.5 * (xy[1] + 0.22), -0.2, 0.8)
        cost = 0.25 * abs(wrap(yaw - pref))
        q, first = self.home, None
        for z in heights:
            q, ep, er = self.ik(np.array([xy[0], xy[1], z]), top_down(yaw), q, iters=120)
            first = q if first is None else first
            margin = np.min(np.minimum(q - self.lo, self.hi - q))
            cost += 60 * ep + 3 * er + 2 * max(0.0, 0.2 - margin)
            cost += 80 * max(0.0, 0.015 - self.clearance(q))
        self.posture = keep
        return cost, first, q

    def hand_hazards(self, q, others):
        """Cost of the hand touching bins or other cubes while closing at arm pose q."""
        hadr = self.robot.hand_qpos_adr
        for c in others:
            pos, _ = self.block(c)
            a = self.cube_adr[c]
            self.d.qpos[a:a + 3] = pos
            self.d.qpos[a + 3:a + 7] = self.hist[-1][c][2]
        obstacles = self.bin_geoms + [g for c in others for g in self.cube_geoms[c]]
        ft = np.zeros(6)
        cost = 0.0
        for closure, weight in ((PRE, 100.0), (0.42, 70.0), (0.5, 50.0)):
            f = closure / 0.5
            fi = 0.0 if self.limp["index"] else f
            fm = 0.0 if self.limp["middle"] else f
            self.d.qpos[hadr] = [0.0, 0.25, 0.0, 1.5 * fi, 0.4 * fi, 1.5 * fm, 0.4 * fm]
            self.fk(q)
            dist = min(mujoco.mj_geomDistance(self.m, self.d, a, b, 0.03, ft)
                       for a in self.hand_geoms for b in obstacles)
            cost += weight * max(0.0, 0.012 - dist)
        self.d.qpos[hadr] = 0.0
        return cost

    def plan(self, cube, cyaw, dest, dyaw, others, avoid, off):
        """Choose hand yaws for picking and placing (cube faces aligned)."""
        h = self.robot.block_half_size
        place_z = dest[2] + 2 * h
        delta = (dyaw - cyaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        places = {}
        best = None
        for k in range(4):
            yaw = wrap(cyaw + k * np.pi / 2)
            g = cube - top_down(yaw) @ off
            g[2] = max(g[2], self.robot.table_height + h + 0.002)
            pick, q_pick, q_grasp = self.pose_cost(g[:2], yaw, [g[2] + 0.11, g[2]])
            hazard, lift = self.hand_hazards(q_grasp, others), 0.0
            if hazard > 0.05:  # would grasping a little higher clear it?
                q_up, _, _ = self.ik(g + [0, 0, 0.006], top_down(yaw), q_grasp)
                higher = self.hand_hazards(q_up, others) + 0.2
                if higher < hazard:
                    hazard, lift = higher, 0.006
            pick += 2.5 * hazard
            pick += sum(1.0 for a in avoid if abs(wrap(yaw - a)) < 0.3)  # failed before
            if best is not None and pick >= best[0]:
                continue
            for j in (-1, 0, 1):
                pyaw = wrap(yaw + delta + j * np.pi / 2)
                key = round(float(pyaw), 4)
                if key not in places:
                    places[key] = self.pose_cost(dest[:2], pyaw, [place_z + 0.05, place_z])
                place, _, q_place = places[key]
                total = pick + place + 0.15 * abs(wrap(pyaw - yaw))
                if best is None or total < best[0]:
                    best = (total, yaw, pyaw, q_pick, q_place, lift)
        print("plan cost %.2f pick yaw %.0f place yaw %.0f" % (best[0], np.degrees(best[1]), np.degrees(best[2])))
        return best[1:]

    # ------------------------------------------------------------------ task
    def probe_fingers(self):
        """Curl a little and see which fingers respond."""
        self.closure = 0.2
        seen = 0
        for _ in range(40):
            yield self._action()
            if self.obs["closure"] > 0.19:
                seen += 1
            if seen >= 7:
                break
        hq = np.asarray(self.obs["qpos"][7:14], float)
        idx, mid = abs(hq[3]), abs(hq[5])
        self.limp["index"] = idx < 0.2
        self.limp["middle"] = mid < 0.2
        if idx < 0.2 or mid < 0.2:
            print("limp finger", self.limp)
        self.closure = 0.0

    def grasp_offset(self):
        """Where the cube centre should sit in the grasp-site frame before closing."""
        z = 0.0
        if self.limp["index"]:
            z = -0.014
        elif self.limp["middle"]:
            z = 0.014
        return np.array([0.0, -0.006, z])

    def stacked(self):
        a, _ = self.block(self.task["target"])
        b, _ = self.block(self.task["destination"])
        return np.linalg.norm(a[:2] - b[:2]) < 0.02 and abs(a[2] - b[2] - 0.05) < 0.01

    def _run(self):
        tgt, dst = self.task["target"], self.task["destination"]
        h = self.robot.block_half_size
        table = self.robot.table_height
        yield from self.probe_fingers()
        avoid = []
        for attempt in range(5):
            if self.stacked() and self.closure == 0.0:
                break
            self.tilt = np.zeros(3)
            cube, cyaw = self.block(tgt)
            dest, dyaw = self.block(dst)
            off = self.grasp_offset()
            names = [c for c in ("red", "green", "blue") if c != tgt]
            yaw, pyaw, q_pick, q_place, raise_by = self.plan(cube, cyaw, dest, dyaw, names, avoid, off)
            self.posture = q_pick
            R = top_down(yaw)

            def grasp_point(c):
                g = c - R @ off
                g[2] = max(g[2], table + h + 0.002) + raise_by
                return g

            # above, then straight down with the fingers already partly curled
            self.closure = PRE
            above = grasp_point(cube) + np.array([0, 0, 0.11])
            p_now = self.cmd_pos()
            if p_now[2] < above[2] - 0.02:
                yield from self.move(np.array([p_now[0], p_now[1], above[2]]), self.yaw, speed=0.25)
            yield from self.move(above, yaw, speed=0.35)
            yield from self.settle(extra=1)
            cube, _ = self.block(tgt)
            yield from self.move(grasp_point(cube), yaw, speed=0.18)
            yield from self.settle(extra=2)

            yield from self.set_closure(1.0, ramp=14, hold=6)

            # lift
            lift = self.cmd_pos()
            dest, _ = self.block(dst)
            lift[2] = max(dest[2], table + h) + 0.05 + 0.061
            yield from self.move(lift, yaw, speed=0.2)
            yield from self.settle(extra=2, correct=False)

            cube, _ = self.block(tgt, 3)
            p_site, R_site = self.measured_pose()
            if cube[2] < table + h + 0.04 or np.linalg.norm(cube - p_site) > 0.11:
                print("grasp failed", attempt, np.round(cube, 3), np.round(p_site, 3))
                avoid.append(yaw)
                yield from self.set_closure(0.0, ramp=6, hold=5)
                yield from self.retreat(0.06)
                continue
            rel = R_site.T @ (cube - p_site)
            print("held, cube-site (hand frame)", np.round(rel, 3))
            pick_point = self.cmd_pos()
            if abs(rel[0]) > 0.03 or abs(rel[2] - off[2]) > 0.028 or self.up_axis(tgt)[2] < 0.9:
                print("bad grasp", attempt)  # set it back down and try differently
                avoid.append(yaw)
                yield from self.put_back(pick_point, yaw)
                continue

            self.posture = q_place
            placed = yield from self.place(tgt, dst, yaw, pyaw)
            if not placed:
                avoid.append(yaw)
                if self.holding(tgt):
                    self.posture = q_pick
                    self.tilt = np.zeros(3)
                    yield from self.put_back(pick_point, yaw)
                else:
                    yield from self.set_closure(0.0, ramp=6, hold=5)
                    yield from self.retreat(0.08)
                continue
            # let go and go straight up
            yield from self.set_closure(0.0, ramp=8, hold=8)
            yield from self.retreat(0.09)
            for _ in range(20):
                yield self._action()
            if self.stacked():
                break
            print("not stacked after release", attempt, np.round(self.block(tgt)[0], 3), np.round(self.block(dst)[0], 3))
        while True:
            yield self._action()

    def put_back(self, pick_point, yaw):
        """Set a badly held cube down where it was picked up."""
        h = self.robot.block_half_size
        above = np.array([pick_point[0], pick_point[1], self.cmd_pos()[2]])
        yield from self.transport(above, yaw)
        down = np.array([pick_point[0], pick_point[1], self.robot.table_height + h + 0.012])
        yield from self.move(down, yaw, speed=0.15)
        yield from self.settle(extra=1, correct=False)
        yield from self.set_closure(0.0, ramp=8, hold=5)
        yield from self.retreat(0.09)

    def retreat(self, height):
        p = self.cmd_pos() + np.array([0, 0, height])
        yield from self.move(p, self.yaw, speed=0.12)
        yield from self.settle(extra=2, correct=False)

    def holding(self, tgt):
        cube, _ = self.block(tgt, 3)
        p_site, _ = self.measured_pose()
        return np.linalg.norm(cube - p_site) < 0.11

    def level(self, tgt):
        """Rotate the hand so that the held cube's top face becomes horizontal."""
        n = self.up_axis(tgt)
        axis = np.cross(n, [0.0, 0.0, 1.0])
        s = np.linalg.norm(axis)
        ang = np.arctan2(s, n[2])
        if ang < 0.025 or ang > 0.6:
            return
        self.tilt = self.tilt + axis / s * ang
        a = np.linalg.norm(self.tilt)
        if a > 0.4:
            self.tilt *= 0.4 / a

    def place(self, tgt, dst, yaw, pyaw):
        h = self.robot.block_half_size
        dest, _ = self.block(dst)
        cube, _ = self.block(tgt, 3)
        p_site, _ = self.measured_pose()
        rel = cube - p_site
        d = wrap(pyaw - yaw)
        rel = rodrigues(np.array([0.0, 0.0, d])) @ rel

        goal = np.array([dest[0], dest[1], dest[2] + 2 * h + 0.045])
        yield from self.transport(goal - rel, pyaw)
        yield from self.settle(extra=2, correct=False)
        if self.holding(tgt) and self.up_axis(tgt)[2] < 0.82:
            print("cube slipped to a bad angle")
            return False

        # descend in stages, servoing on the observed cube
        for height, spd in ((0.035, 0.1), (0.014, 0.08), (0.003, 0.05), (0.0, 0.03), (0.0, 0.03)):
            if not self.holding(tgt):
                print("lost cube while placing")
                return False
            self.level(tgt)
            dest, _ = self.block(dst)
            cube, _ = self.block(tgt, 3)
            goal = np.array([dest[0], dest[1], dest[2] + 2 * h + height])
            err = goal - cube
            tilt_err = np.arccos(min(1.0, self.up_axis(tgt)[2]))
            if height == 0.0 and np.linalg.norm(err[:2]) < 0.004 and abs(err[2]) < 0.0015 and tilt_err < 0.04:
                break
            yield from self.move(self.cmd_pos() + err, pyaw, speed=spd)
            yield from self.settle(extra=3, correct=False)
        print("place error", np.round(self.block(tgt, 3)[0] - self.block(dst)[0], 4),
              "tilt", np.round(np.degrees(np.arccos(min(1.0, self.up_axis(tgt)[2]))), 1))
        return True
