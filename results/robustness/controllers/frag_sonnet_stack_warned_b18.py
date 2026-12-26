"""Stack one cube on another with the G1 right arm + Dex3 hand.

Phases: (1) move over a free table spot and lower the thumb until it touches, to
calibrate the shoulder-pitch sensor; (2) top-down grasp; (3) carry and place with
feedback on the observed cube pose; (4) release, check, retry if needed.
All internal joint vectors are "true" angles; measured = true + delta (shoulder pitch).
"""
import numpy as np
import mujoco

E0 = np.array([1.0, 0, 0, 0, 0, 0, 0])
Z = np.array([0.0, 0.0, 1.0])
YAW_PREF = 0.4
REF = np.array([0.5, -0.9, -0.3, 0.3, 0.0, 0.0, 0.0])   # null-space posture, elbow clear of the torso
GRASP_DZ = 0.007          # grasp site above cube center when grasping
CLOSE = 1.0


def rot_between(a, b):
    """Rotation matrix taking unit vector a to unit vector b."""
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def rotvec(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.ravel())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def rot_from_vec(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, v / a, a)
    M = np.zeros(9)
    mujoco.mju_quat2Mat(M, q)
    return M.reshape(3, 3)


def quat_mat(q):
    M = np.zeros(9)
    mujoco.mju_quat2Mat(M, np.asarray(q, float))
    return M.reshape(3, 3)


def top_down(yaw, pitch=0.0):
    """Site frame with palm down, fingers along heading yaw, dipped by pitch."""
    c, s = np.cos(pitch), np.sin(pitch)
    x = np.array([np.cos(yaw) * c, np.sin(yaw) * c, -s])
    y = np.array([-np.cos(yaw) * s, -np.sin(yaw) * s, -c])
    return np.column_stack([x, y, np.cross(x, y)])


def cube_up_and_yaw(quat):
    """(axis of the cube closest to world up, yaw of a horizontal face normal)."""
    R = quat_mat(quat)
    i = int(np.argmax(np.abs(R[2])))
    up = R[:, i] * np.sign(R[2, i])
    h = R[:, (i + 1) % 3]
    return up, float(np.arctan2(h[1], h[0]))


class Controller:
    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        m = self.m = robot.model
        self.d = mujoco.MjData(m)
        self.sid = m.site(robot.grasp_site).id
        self.dt = robot.control_dt
        self.th = robot.table_height
        self.lo, self.hi = robot.arm_lower, robot.arm_upper
        ids = []
        for j in robot.arm_joints:
            jid = m.joint(j).id
            ids.append(next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == jid))
        self.kp = m.actuator_gainprm[ids, 0].copy()
        self.kv = -m.actuator_biasprm[ids, 2].copy()
        self.hand_bodies = [i for i in range(m.nbody)
                            if m.body(i).name.startswith("right_hand") or m.body(i).name.startswith("right_wrist")]
        self.arm_bodies = {i for i in range(m.nbody) if m.body(i).name.startswith(
            ("right_shoulder", "right_elbow", "right_wrist", "right_hand"))}
        self.cube_adr = [int(m.jnt_qposadr[j]) for j in range(m.njnt)
                         if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and "block" in m.body(m.jnt_bodyid[j]).name]
        self.torso = m.body("torso_link").id
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == self.torso:
                m.geom_margin[g] = 0.02      # private model: report near misses with the torso
        self.hand_geoms = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in self.hand_bodies and (m.geom_contype[g] or m.geom_conaffinity[g]):
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = m.geom_dataid[g]
                    a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                    v = m.mesh_vert[a:a + n].copy()
                else:
                    s = m.geom_size[g]
                    v = np.array([[i * s[0], j * s[1], k * s[2]] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
                self.hand_geoms.append((g, v))
        self.delta = 0.0
        self.qc = np.array(robot.home_arm, float)   # commanded true joints
        self.cl = 0.0
        self.tp, self.tR = self.fk(self.qc)
        self.obs = None
        self.side_offset = 0.0     # cube position along site z at grasp (limp finger)
        self.tried = []            # probe spots already used
        self.avoid = []            # grasp headings that failed or gave a bad grip
        self.regripped = False
        self.gen = None

    # ---------------------------------------------------------------- kinematics
    def _set(self, q, hand=None):
        self.d.qpos[self.r.arm_qpos_adr] = q
        if hand is not None:
            self.d.qpos[self.r.hand_qpos_adr] = hand
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def fk(self, q):
        self._set(q)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def ik(self, pos, R, q0, iters=25):
        m, d = self.m, self.d
        q = q0.copy()
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        home = REF
        err = (1e9, 1e9)
        for _ in range(iters):
            self._set(q)
            p = d.site_xpos[self.sid]
            Rc = d.site_xmat[self.sid].reshape(3, 3)
            ep = pos - p
            er = rotvec(R @ Rc.T)
            err = (np.linalg.norm(ep), np.linalg.norm(er))
            if err[0] < 2e-4 and err[1] < 2e-3:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.vstack([jp[:, self.r.arm_dof_adr], 0.3 * jr[:, self.r.arm_dof_adr]])
            e = np.r_[ep, 0.3 * er]
            Ji = J.T @ np.linalg.inv(J @ J.T + 3e-5 * np.eye(6))
            dq = Ji @ e + (np.eye(7) - Ji @ J) @ (0.03 * (home - q))
            n = np.abs(dq).max()
            if n > 0.25:
                dq *= 0.25 / n
            q = np.clip(q + dq, self.lo, self.hi)
        return q, err

    def solve(self, pos, R, seed=None):
        """IK from a few seeds; the score adds a penalty if the arm would hit the torso or table."""
        best = None
        for s in (self.qc if seed is None else seed, REF, self.r.home_arm):
            q, err = self.ik(pos, R, s, iters=80)
            score = err[0] + 0.1 * err[1]
            if score < 4e-3 and self.collides(q):
                score += 0.02
            if best is None or score < best[0]:
                best = (score, q)
            if score < 1e-3:
                break
        return best[1], best[0]

    def collides(self, q):
        m, d = self.m, self.d
        for adr in self.cube_adr:
            d.qpos[adr:adr + 3] = (3.0, 0.3 * adr, 0.3)
        d.qpos[self.r.arm_qpos_adr] = q
        d.qpos[self.r.hand_qpos_adr] = 0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_collision(m, d)
        for c in range(d.ncon):
            con = d.contact[c]
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            if (b1 in self.arm_bodies) == (b2 in self.arm_bodies):
                continue
            if con.dist < (0.005 if self.torso in (b1, b2) else -0.004):
                return True
        return False

    def min_hand_z(self, q, hand):
        self._set(q, hand)
        d = self.d
        mujoco.mj_camlight(self.m, d)
        return min((d.geom_xpos[g][2] + (v @ d.geom_xmat[g].reshape(3, 3)[2]).min()) for g, v in self.hand_geoms)

    # ---------------------------------------------------------------- observation helpers
    def true_q(self):
        return self.obs["qpos"][:7] - self.delta * E0

    def block(self, c):
        return np.array(self.obs["blocks"][c]["pos"], float)

    def site_now(self):
        return self.fk(self.true_q())

    # ---------------------------------------------------------------- primitives (generators)
    def step(self):
        a = np.r_[self.qc + self.delta * E0, self.cl]
        self.obs = yield a

    def hold(self, n):
        for _ in range(n):
            yield from self.step()

    def settle(self, max_steps=40, tol=0.03):
        """Wait until the last command has been executed and the arm is still."""
        cmd = self.qc + self.delta * E0
        for i in range(max_steps):
            yield from self.step()
            o = self.obs
            if (np.abs(o["arm_target"] - cmd).max() < 2e-3 and np.abs(o["qvel"][:7]).max() < tol
                    and abs(o["closure"] - self.cl) < 1e-3):
                break

    def move(self, pos, R=None, speed=0.2, wspeed=2.0):
        """Straight-line Cartesian move of the grasp site."""
        R = self.tR if R is None else R
        p0, R0 = self.tp.copy(), self.tR.copy()
        rv = rotvec(R @ R0.T)
        dur = max(np.linalg.norm(pos - p0) / speed, np.linalg.norm(rv) / wspeed)
        n = max(1, int(np.ceil(dur / self.dt)))
        for i in range(1, n + 1):
            s = i / n
            s = 0.5 * s + 0.5 * s * s * (3 - 2 * s)
            self.tp = p0 + s * (pos - p0)
            self.tR = rot_from_vec(s * rv) @ R0
            q, _ = self.ik(self.tp, self.tR, self.qc)
            self.qc = self.qc + np.clip(q - self.qc, -0.078, 0.078)
            yield from self.step()
        for _ in range(20):    # finish if joint speed limit truncated the path
            q, _ = self.ik(self.tp, self.tR, self.qc)
            if np.abs(q - self.qc).max() < 2e-3:
                break
            self.qc = self.qc + np.clip(q - self.qc, -0.078, 0.078)
            yield from self.step()

    def move_joint(self, q_goal, speed=1.4):
        q0 = self.qc.copy()
        n = max(1, int(np.ceil(np.abs(q_goal - q0).max() / (speed * self.dt))))
        for i in range(1, n + 1):
            self.qc = q0 + (i / n) * (q_goal - q0)
            yield from self.step()
        self.tp, self.tR = self.fk(self.qc)

    def set_closure(self, target, steps):
        c0 = self.cl
        for i in range(1, steps + 1):
            self.cl = c0 + (target - c0) * i / steps
            yield from self.step()

    def wait_hand(self, max_steps=30):
        for i in range(max_steps):
            yield from self.step()
            if i >= 3 and abs(self.obs["closure"] - self.cl) < 1e-3 and np.abs(self.obs["qvel"][7:]).max() < 0.15:
                break

    # ---------------------------------------------------------------- calibration
    def probe_point(self):
        cubes = [self.block(c)[:2] for c in ("red", "green", "blue")]
        R = top_down(YAW_PREF)
        cands = []
        for x in (0.33, 0.30, 0.27, 0.24, 0.21):
            for y in (-0.36, -0.32, -0.27, -0.22, -0.17, -0.12, -0.07, -0.02, 0.03, 0.08):
                p = np.array([x, y])
                if any(np.linalg.norm(p - t) < 0.01 for t in self.tried):
                    continue
                thumb = p - 0.047 * R[:2, 0]
                dist = min(min(np.linalg.norm(thumb - c), np.linalg.norm(thumb + 0.03 * R[:2, 0] - c))
                           for c in cubes)
                score = min(dist, 0.12) + 0.1 * min(x - 0.27, 0.0) - 0.05 * abs(y + 0.2)
                cands.append((-score, x, y))
        for _, x, y in sorted(cands):
            if self.path_clear(x, y, R):
                return np.array([x, y]), R
        return np.array([0.27, -0.25]), R

    def path_clear(self, x, y, R):
        q, e = self.solve(np.array([x, y, self.th + 0.13]), R, seed=self.r.home_arm)
        if e > 3e-3:
            return False
        for h in (0.11, 0.09, 0.07, 0.05, 0.04):
            q, err = self.ik(np.array([x, y, self.th + h]), R, q, iters=15)
            if err[0] > 3e-3 or self.collides(q):
                return False
        return True

    def residual(self):
        o = self.obs
        return self.kp * (o["arm_target"] - o["qpos"][:7]) - self.kv * o["qvel"][:7]

    def calibrate(self):
        for attempt in range(2):
            done = yield from self.probe()
            if done:
                break

    def probe(self):
        """Lower the thumb to the table at a free spot; False if a cube was in the way."""
        p, R = self.probe_point()
        self.tried.append(p)
        cubes0 = [self.block(c) for c in ("red", "green", "blue")]
        start = np.array([p[0], p[1], self.th + 0.135])
        # exercise the fingers on the way, to find a dead one
        self.cl = 0.4
        # stay high on the way there: the hand may be several cm lower than it reads
        yield from self.move(start + 0.08 * Z, R, speed=0.45)
        yield from self.wait_hand()
        h = self.obs["qpos"][7:]
        index_ok, middle_ok = abs(h[3]) > 0.5, abs(h[5]) > 0.5
        if not index_ok and middle_ok:
            self.side_offset = -0.016
        elif not middle_ok and index_ok:
            self.side_offset = 0.016
        print("finger check index", index_ok, "middle", middle_ok)
        self.cl = 0.0
        yield from self.move(start, R, speed=0.25)
        yield from self.settle()
        yield from self.wait_hand()
        hand0 = self.obs["qpos"][7:].copy()
        # lower at constant speed until something touches
        contact = None
        z = self.tp[2]
        rows, samples, moving = [], [], 0
        base = None
        while z > self.th - 0.04:
            z -= 0.0018
            self.tp = np.array([p[0], p[1], z])
            qn, _ = self.ik(self.tp, self.tR, self.qc)
            self.qc = self.qc + np.clip(qn - self.qc, -0.078, 0.078)
            yield from self.step()
            res = self.residual()
            hand = self.obs["qpos"][7:].copy()
            rows.append((res, self.obs["qpos"][:7].copy(), hand))
            if any(np.linalg.norm(self.block(c) - b) > 0.002 for c, b in zip(("red", "green", "blue"), cubes0)):
                print("probe touched a cube; moving elsewhere")
                self.qc = self.obs["qpos"][:7] - self.delta * E0
                self.tp, self.tR = self.fk(self.qc)
                yield from self.move(self.tp + np.array([0, 0, 0.08]), speed=0.2)
                return False
            # count samples only once the arm really moves (commands may lag)
            if moving or np.abs(self.obs["qvel"][:7]).max() > 0.03:
                moving += 1
            if moving <= 8:
                continue
            if len(samples) < 6:
                samples.append(res)
                base = np.mean(samples, axis=0)
                continue
            dev = np.abs(res - base).max()
            fdev = np.abs(hand - hand0)[:3].max()
            prev = np.abs(rows[-2][0] - base).max()
            # a table pushes the hand straight up: the servo torques must point that way
            jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
            self._set(self.true_q())
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.sid)
            jz = -jp[2, self.r.arm_dof_adr]
            dr = res - base
            upward = float(dr @ jz / (np.linalg.norm(dr) * np.linalg.norm(jz) + 1e-9)) > 0.6
            if (upward and ((dev > 2.0 and prev > 1.2) or dev > 5.0)) or fdev > 0.03:
                contact = rows[-2]
                print("contact dbg z=%.3f dev=%.2f fdev=%.3f prev=%.2f n=%d" % (z - self.th, dev, fdev, prev, moving),
                      np.round(res - base, 2))
                break
        if contact is None:
            print("probe: no contact")
            yield from self.move(self.tp + np.array([0, 0, 0.08]), speed=0.2)
            return True
        _, qm, hand = contact
        grid = np.radians(np.arange(-12, 12.01, 0.25))
        zs = np.array([self.min_hand_z(qm - d * E0, hand) for d in grid])
        est = float(grid[int(np.argmin(np.abs(zs - (self.th - 0.001))))])
        deg = np.degrees(est)
        if abs(deg) > 10.5:       # not the table: something else stopped the hand
            yield from self.move(self.tp + np.array([0, 0, 0.08]), speed=0.2)
            return False
        if abs(deg) < 3.5:
            new = 0.0
        elif 5.5 < abs(deg) < 10.5:
            new = np.radians(8.0) * np.sign(deg)
        else:
            new = est
        print("probe contact at t=%.2f, delta estimate %.2f deg -> %.1f" % (self.obs["t"], deg, np.degrees(new)))
        self.set_delta(new)
        # back off straight up
        self.qc = self.obs["qpos"][:7] - self.delta * E0
        self.tp, self.tR = self.fk(self.qc)
        yield from self.move(self.tp + np.array([0, 0, 0.07]), speed=0.2)
        return True

    def set_delta(self, new):
        self.qc = self.qc - (new - self.delta) * E0   # keep the sent command unchanged
        self.delta = new
        self.tp, self.tR = self.fk(self.qc)

    # ---------------------------------------------------------------- grasp
    def choose_grasp(self, cube, others):
        pos = self.block(cube)
        _, yaw0 = cube_up_and_yaw(self.obs["blocks"][cube]["quat"])
        cands = []
        dp = self.block(self.task["destination"])
        for k in range(-6, 7):
            yaw = yaw0 + k * np.pi / 2
            if not -0.9 < yaw < 1.9:
                continue
            for pitch in (0.0, 0.3):
                R = top_down(yaw, pitch)
                cost = abs(yaw - YAW_PREF) + pitch
                for c in others:
                    o = self.block(c)
                    if abs(o[2] - pos[2]) > 0.04 and o[2] < pos[2]:
                        continue
                    # thumb behind the cube, the two fingers sweeping down in front of it
                    for ox, oz in ((-0.05, 0.0), (0.045, 0.029), (0.045, -0.029), (0.07, 0.029), (0.07, -0.029)):
                        spot = pos[:2] + ox * R[:2, 0] + (oz - self.side_offset) * R[:2, 2]
                        dist = np.linalg.norm(spot - o[:2])
                        cost += 30 * max(0.0, 0.058 - dist)
                cost += 0.6 * sum(1 for a in self.avoid if abs(a - yaw) < 0.3)
                # curling fingers reach ahead of the cube: keep them off bin walls
                for centre in self.r.bin_xy.values():
                    for spot, weight in ((pos, 1.0), (dp, 0.6)):
                        tip = spot[:2] + 0.085 * R[:2, 0] / np.linalg.norm(R[:2, 0])
                        gap = np.max(np.abs(tip - np.array(centre))) - (self.r.bin_inner_half_size + 0.025)
                        cost += weight * 60 * max(0.0, min(-gap + 0.005, 0.05))
                site = pos + GRASP_DZ * Z - self.side_offset * R[:, 2]
                _, e1 = self.solve(site, R)
                _, e2 = self.solve(site + 0.09 * Z, R)
                _, e3 = self.solve(dp + 0.06 * Z, R)
                cost += 100 * (e1 + e2 + 0.7 * e3)
                cands.append((cost, yaw, pitch))
        return min(cands)[1:]

    def grasp(self, cube):
        others = [c for c in ("red", "green", "blue") if c != cube]
        yaw, pitch = self.choose_grasp(cube, others)
        R = top_down(yaw, pitch)

        def site_for():
            return self.block(cube) + GRASP_DZ * Z - self.side_offset * R[:, 2]

        if self.cl > 0:
            yield from self.set_closure(0.0, 12)
        above = site_for() + 0.095 * Z
        if self.tp[2] < above[2] - 0.02:     # retract straight up before turning the hand
            yield from self.move(np.array([self.tp[0], self.tp[1], above[2] + 0.02]), speed=0.2)
        yield from self.move(above, R, speed=0.3)
        yield from self.settle()
        # correct residual hand error before descending
        sp, _ = self.site_now()
        bias = self.tp - sp
        bias *= min(1.0, 0.02 / (np.linalg.norm(bias) + 1e-9))
        g = site_for() + bias
        yield from self.move(g + 0.04 * Z, R, speed=0.2)
        yield from self.move(g, R, speed=0.1)
        yield from self.settle()
        yield from self.set_closure(CLOSE, 15)
        yield from self.wait_hand()
        lift = np.array([self.tp[0], self.tp[1], self.th + 0.155])
        yield from self.move(lift, speed=0.18)
        yield from self.settle()
        ok = self.holding(cube)
        print("t=%.2f grasp %s yaw %.2f ok=%s cube %s" % (self.obs["t"], cube, yaw, ok, np.round(self.block(cube), 3)))
        if ok:
            sp, sm = self.site_now()
            x = float(sm[:, 0] @ (self.block(cube) - sp))
            if not -0.042 < x < 0.022 and not self.regripped:
                self.regripped = True
                # badly seated cube: it would be dragged on release, so put it back and regrasp
                print("bad grip x=%.3f, regrasping" % x)
                self.avoid.append(yaw)
                yield from self.move(np.array([self.tp[0], self.tp[1], g[2] + 0.004]), speed=0.12)
                yield from self.settle()
                yield from self.set_closure(0.0, 15)
                yield from self.wait_hand()
                yield from self.move(self.tp + 0.09 * Z, speed=0.1)
                return (yield from self.grasp(cube))
        else:
            self.avoid.append(yaw)     # try another heading next time, if there is a good one
        return ok

    def holding(self, cube):
        sp, _ = self.site_now()
        b = self.block(cube)
        return b[2] > self.th + 0.06 and np.linalg.norm(b - sp) < 0.11

    # ---------------------------------------------------------------- place
    def correction(self, cube, dest, height, level=True):
        """New hand target that puts the held cube at `height` above dest, level and aligned."""
        b, dp = self.block(cube), self.block(dest)
        goal = dp + height * Z
        Rf = np.eye(3)
        if level:
            up, yaw = cube_up_and_yaw(self.obs["blocks"][cube]["quat"])
            _, dyaw = cube_up_and_yaw(self.obs["blocks"][dest]["quat"])
            Rl = rot_between(up, Z)
            h = Rl @ np.array([np.cos(yaw), np.sin(yaw), 0])
            yaw = np.arctan2(h[1], h[0])
            turn = (dyaw - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
            for t in (turn, turn - np.sign(turn) * np.pi / 2, 0.0):
                Rf = rot_z(t) @ Rl
                R = Rf @ self.tR
                p = self.tp + (goal - b) + (np.eye(3) - Rf) @ (b - self.site_now()[0])
                _, e = self.solve(p, R)
                if e < 4e-3:
                    break
            else:
                Rf = np.eye(3)
        sp, _ = self.site_now()
        rel = b - sp
        if np.linalg.norm(rel) > 0.09:
            rel = np.zeros(3)
        p = self.tp + (goal - b) + (np.eye(3) - Rf) @ rel
        return p, Rf @ self.tR

    def place(self, cube, dest):
        carry = self.th + 0.155
        # coarse move over the destination
        p, R = self.correction(cube, dest, 0.095, level=True)
        p[2] = max(p[2], self.block(dest)[2] + 0.11)
        yield from self.move(p, R, speed=0.25, wspeed=1.5)
        yield from self.settle()
        if not self.holding_high(cube, dest):
            return False
        for height, speed in ((0.075, 0.12), (0.062, 0.08)):
            p, R = self.correction(cube, dest, height)
            yield from self.move(p, R, speed=speed, wspeed=1.0)
            yield from self.settle()
            if not self.near(cube, dest, 0.07):
                return False
        # final descent, closed loop on the cube
        for it in range(6):
            b, dp = self.block(cube), self.block(dest)
            rel = b - dp
            if rel[2] < 0.053 and np.linalg.norm(rel[:2]) < 0.008:
                break
            aligned = np.linalg.norm(rel[:2]) < 0.008
            h = 0.0505 if aligned else max(min(rel[2], 0.064), 0.058)
            p, R = self.correction(cube, dest, h, level=it < 3)
            yield from self.move(p, R, speed=0.05, wspeed=0.8)
            yield from self.settle(tol=0.02)
            if not self.near(cube, dest, 0.07):
                return False
        rel = self.block(cube) - self.block(dest)
        print("t=%.2f releasing, offset %s" % (self.obs["t"], np.round(rel, 4)))
        yield from self.set_closure(0.5, 10)
        yield from self.set_closure(0.0, 12)
        yield from self.wait_hand()
        yield from self.move(self.tp + 0.09 * Z, speed=0.1)
        yield from self.settle()
        return True

    def holding_high(self, cube, dest):
        sp, _ = self.site_now()
        return np.linalg.norm(self.block(cube) - sp) < 0.11 and self.block(cube)[2] > self.block(dest)[2] + 0.04

    def near(self, cube, dest, tol):
        sp, _ = self.site_now()
        b, dp = self.block(cube), self.block(dest)
        return np.linalg.norm(b - sp) < 0.11 and np.linalg.norm(b[:2] - dp[:2]) < tol and b[2] > dp[2] + 0.03

    def stacked(self, cube, dest):
        rel = self.block(cube) - self.block(dest)
        return np.linalg.norm(rel[:2]) < 0.018 and abs(rel[2] - 0.05) < 0.008

    # ---------------------------------------------------------------- main script
    def script(self):
        cube, dest = self.task["target"], self.task["destination"]
        yield from self.calibrate()
        fails = 0
        alternatives = None
        while True:
            if self.stacked(cube, dest):
                if self.cl > 0:
                    yield from self.set_closure(0.0, 15)
                sp, _ = self.site_now()
                if np.linalg.norm(sp - self.block(cube)) < 0.08:
                    yield from self.move(self.tp + 0.09 * Z, speed=0.1)
                yield from self.hold(10)
                continue
            ok = yield from self.grasp(cube)
            if not ok:
                fails += 1
                if fails >= 3:
                    # calibration may be wrong: try the other shoulder hypotheses
                    if alternatives is None:
                        e = np.radians(8.0)
                        alternatives = [d for d in (0.0, e, -e) if abs(d - self.delta) > 0.05]
                        alternatives.append(self.delta)
                    self.set_delta(alternatives[(fails - 3) % len(alternatives)])
                    print("switching delta to", np.degrees(self.delta))
                yield from self.set_closure(0.0, 8)
                yield from self.move(self.tp + 0.05 * Z, speed=0.2)
                yield from self.settle()
                continue
            yield from self.place(cube, dest)
            yield from self.hold(3)

    def act(self, obs):
        try:
            if self.gen is None:
                self.obs = obs
                self.gen = self.script()
                return next(self.gen)
            return self.gen.send(obs)
        except Exception as exc:      # never crash the episode: hold still and start over
            print("script error:", repr(exc))
            self.gen = None
            return np.r_[self.qc + self.delta * E0, self.cl]
