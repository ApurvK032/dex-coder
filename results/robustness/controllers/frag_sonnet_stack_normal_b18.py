
import numpy as np
import mujoco

DOWN = np.array([0.0, 0.0, -1.0])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def hand_rot(psi):
    """palm down, fingers pointing horizontally at heading psi."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    return np.column_stack([x, DOWN, np.cross(x, DOWN)])


def heading(psi):
    return np.array([np.cos(psi), np.sin(psi), 0.0])


class Controller:
    TRAVEL_Z = 0.915
    GRASP_DZ = 0.008      # site height above cube centre when grasping
    GRASP_X = -0.004      # wanted cube position along hand x at grasp
    PSI_PREF = np.radians(18)   # most comfortable hand heading
    ELBOW_Y = -0.29       # elbow is pushed outward of this (redundant joint)
    PRE_CURL = 0.28       # finger closure while approaching
    DEBUG = False

    def __init__(self, robot, task):
        self.r = robot
        self.task = task
        self.m = robot.model
        self.d = mujoco.MjData(self.m)
        self.sid = self.m.site(robot.grasp_site).id
        self.elbow = self.m.body("right_elbow_link").id
        self.target = task["target"]
        self.dest = task["destination"]
        self.dt = robot.control_dt
        self.q_ik = None
        self.q_int = np.zeros(7)
        self.q_rest = robot.home_arm.copy()
        self.closure = 0.0
        self.filt = {}
        self.state = "init"
        self.t_state = 0.0
        self.t = 0.0
        self.attempts = 0
        self.nudges = 0
        self.place_off = np.zeros(3)
        self.last_psi = None
        self.count = 0

        # which body pairs count as the arm pressing into the robot
        names = [self.m.body(i).name for i in range(self.m.nbody)]
        self.is_arm = [n.startswith("right_") and "hip" not in n and "knee" not in n
                       and "ankle" not in n for n in names]
        self.is_trunk = [any(k in n for k in ("torso", "waist", "pelvis", "hip")) for n in names]

    # ---------------- kinematics ----------------
    def ik(self, p, psi, q0, iters=6, rest=0.02, push_max=0.15, q_rest=None):
        m, d, r = self.m, self.d, self.r
        R = hand_rot(psi)
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        lo, hi = r.arm_lower + 0.02, r.arm_upper - 0.02
        hi[1] = 0.0      # keep the upper arm clear of the torso
        q = np.clip(q0, r.arm_lower, r.arm_upper)
        q[1] = min(q[1], hi[1])

        def error(q):
            d.qpos[r.arm_qpos_adr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            Rc = d.site_xmat[self.sid].reshape(3, 3)
            ep = p - d.site_xpos[self.sid]
            eo = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            return ep, eo

        for _ in range(iters):
            ep, eo = error(q)
            e = np.r_[ep, 0.3 * eo]
            mujoco.mj_jacSite(m, d, jp, jr, self.sid)
            J = np.vstack([jp[:, r.arm_dof_adr], 0.3 * jr[:, r.arm_dof_adr]])
            # secondary aim: elbow out, away from the torso
            mujoco.mj_jacBody(m, d, jp, jr, self.elbow)
            gap = max(0.0, d.xpos[self.elbow][1] - self.ELBOW_Y)
            push = np.clip(-3.0 * gap * jp[1, r.arm_dof_adr], -push_max, push_max)
            free = np.ones(7, bool)
            fixed = np.zeros(7)
            for _k in range(4):   # lock joints that would cross a limit, resolve with the rest
                Jf = J * free
                Ji = Jf.T @ np.linalg.inv(Jf @ Jf.T + 1e-4 * np.eye(6))
                null = (rest * ((r.home_arm if q_rest is None else q_rest) - q) + push) * free
                dq = Ji @ (e - J @ fixed) + null - Ji @ (Jf @ null)
                dq = np.clip(dq, -0.2, 0.2) * free + fixed
                bad = free & ((q + dq > hi) | (q + dq < lo))
                if not bad.any():
                    break
                fixed[bad] = np.clip(q + dq, lo, hi)[bad] - q[bad]
                free &= ~bad
            q = np.clip(q + dq, r.arm_lower, r.arm_upper)
        ep, eo = error(q)
        return q, np.linalg.norm(ep), np.linalg.norm(eo)

    def self_collision(self, q):
        """1 if the arm would press into the body in pose q."""
        m, d = self.m, self.d
        d.qpos[self.r.arm_qpos_adr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_collision(m, d)
        for j in range(d.ncon):
            con = d.contact[j]
            a = m.geom_bodyid[con.geom1]
            b = m.geom_bodyid[con.geom2]
            if (self.is_arm[a] and self.is_trunk[b]) or (self.is_arm[b] and self.is_trunk[a]):
                return 1.0
        return 0.0

    def reach(self, poses):
        """penalty for a sequence of (point, heading) poses solved one after another."""
        q = self.q_ik.copy()
        total = 0.0
        for p, psi in poses:
            q, ep, eo = self.ik(p, psi, q, iters=50)
            margin = np.min(np.minimum(q - self.r.arm_lower, self.r.arm_upper - q))
            total += 100.0 * max(0.0, ep + 0.1 * eo - 0.005) + 0.5 * max(0.0, 0.12 - margin)
            total += 5.0 * self.self_collision(q)
        self.q_reached = q
        return total

    # ---------------- planning helpers ----------------
    def clearance_penalty(self, centre, psi, others):
        """other cubes (or bin walls) where the thumb comes down or the fingers sweep."""
        c, s = np.cos(psi), np.sin(psi)
        pen = 0.0
        for o in others:
            if o[2] < self.r.table_height:
                continue
            rel = o[:2] - centre[:2]
            u = c * rel[0] + s * rel[1]          # along the fingers
            w = -s * rel[0] + c * rel[1]
            yaw = next((b["yaw"] for b in self.blocks.values() if b["pos"] is o), psi + 0.4)
            h = 0.025 * (abs(np.cos(yaw - psi)) + abs(np.sin(yaw - psi)))   # half extent
            # thumb occupies x in [-0.059, -0.035], half width 0.013
            du = max(0.0, -0.059 - (u + h), (u - h) + 0.035)
            dw = max(0.0, abs(w) - h - 0.013)
            pen += 3.0 * max(0.0, 1.0 - np.hypot(du, dw) / 0.011)
            # part-curled fingers occupy x in [0.045, 0.09], half width 0.042
            du = max(0.0, 0.045 - (u + h), (u - h) - 0.09)
            dw = max(0.0, abs(w) - h - 0.042)
            pen += 2.0 * max(0.0, 1.0 - np.hypot(du, dw) / 0.012)
        pen += 1.0 * self.bin_overlap(centre, psi)
        return pen

    def grasp_point(self, tgt, psi):
        g = tgt - self.GRASP_X * heading(psi)
        g[2] = max(tgt[2] + self.GRASP_DZ, self.r.table_height + 0.031)
        return g

    def bin_overlap(self, centre, psi):
        """how much of the finger sweep lies over a bin."""
        c, s = np.cos(psi), np.sin(psi)
        half = self.r.bin_inner_half_size + self.r.bin_wall_thickness + 0.01
        n = 0
        for bx, by in self.r.bin_xy.values():
            for u in (0.05, 0.07, 0.09):
                for w in (-0.04, 0.0, 0.04):
                    x = centre[0] + c * u - s * w
                    y = centre[1] + s * u + c * w
                    if abs(x - bx) < half and abs(y - by) < half:
                        n += 1
        return n

    def choose_grasp_psi(self):
        b = self.blocks
        c = b[self.target]["pos"]
        d = b[self.dest]["pos"]
        yaw = b[self.target]["yaw"]
        others = [b[n]["pos"] for n in b if n != self.target]
        cands = []
        for k in range(4):
            for off in (0, 12, -12, 22, -22):
                psi = wrap(yaw + k * np.pi / 2 + np.radians(off))
                if abs(wrap(psi - self.PSI_PREF)) > np.radians(130):
                    continue
                cost = 0.4 * abs(wrap(psi - self.PSI_PREF)) + 0.02 * abs(off)
                cost += 2.0 * self.clearance_penalty(c, psi, others)
                if self.last_psi is not None:      # after a failure, try something else
                    cost += 0.8 * max(0.0, 1.0 - abs(wrap(psi - self.last_psi)))
                cands.append((cost, psi))
        cands.sort()
        best = None
        for cost, psi in cands:
            if best is not None and cost >= best[0]:
                break   # reach penalties are non-negative
            g = self.grasp_point(c, psi)
            cost += self.reach([(np.array([g[0], g[1], self.TRAVEL_Z]), psi), (g, psi)])
            if best is None or cost < best[0]:
                best = (cost, psi, self.q_reached)
        self.q_rest = best[2]
        return best[1]

    def choose_place_psi(self, psi_now, delta):
        """hand heading for placing: reachable first, cube faces aligned if convenient."""
        b = self.blocks
        d = b[self.dest]["pos"]
        third = [b[n]["pos"] for n in b if n not in (self.target, self.dest)]
        base = b[self.dest]["yaw"] + delta
        aligned = [wrap(base + k * np.pi / 2) for k in range(4)]
        raw = [(a, 0.0) for a in aligned if abs(wrap(a - self.PSI_PREF)) < 1.6]
        raw += [(wrap(psi_now + np.radians(o)), 0.25) for o in (0, 20, -20, 40, -40)]
        raw += [(np.radians(o), 0.25) for o in (0, 18, 40, 65)]
        cands = []
        for a, extra in raw:
            cost = extra + 0.2 * abs(wrap(a - psi_now)) + 0.35 * abs(wrap(a - self.PSI_PREF))
            cost += 0.7 * self.clearance_penalty(d, a, third)
            cands.append((cost, a))
        cands.sort()
        best = None
        for cost, a in cands:
            if best is not None and cost >= best[0]:
                break
            cost += self.reach([(np.array([d[0], d[1], d[2] + 0.075]), a),
                                (np.array([d[0], d[1], d[2] + 0.055]), a)])
            if best is None or cost < best[0]:
                best = (cost, a, self.q_reached)
        self.q_rest = best[2]
        return best[1]

    # ---------------- helpers ----------------
    def go(self, state):
        if self.DEBUG:
            print(f"t={self.t:.2f} {self.state} -> {state}")
        self.state = state
        self.t_state = self.t
        self.count = 0

    def move(self, p, psi, speed):
        """advance the commanded pose toward (p, psi); True once it has arrived."""
        step = speed * self.dt
        dv = p - self.cmd_p
        n = np.linalg.norm(dv)
        done = True
        if n > step:
            self.cmd_p = self.cmd_p + dv / n * step
            done = False
        else:
            self.cmd_p = p.copy()
        dpsi = wrap(psi - self.cmd_psi)
        maxr = 1.8 * self.dt
        if abs(dpsi) > maxr:
            self.cmd_psi = wrap(self.cmd_psi + np.sign(dpsi) * maxr)
            done = False
        else:
            self.cmd_psi = psi
        return done

    def settled(self, site, qvel, tol):
        return np.linalg.norm(site - self.cmd_p) < tol and np.max(np.abs(qvel[:7])) < 0.3

    def update_blocks(self, obs):
        self.blocks = {}
        for n, b in obs["blocks"].items():
            p = np.array(b["pos"], float)
            if n not in self.filt or np.linalg.norm(p - self.filt[n]) > 0.012:
                self.filt[n] = p
            else:
                self.filt[n] = self.filt[n] + 0.35 * (p - self.filt[n])
            self.blocks[n] = {"pos": self.filt[n], "yaw": float(b["yaw"]),
                              "speed": float(np.linalg.norm(b["linvel"]))}

    def stacked(self):
        a = self.blocks[self.target]["pos"]
        b = self.blocks[self.dest]["pos"]
        return np.linalg.norm(a[:2] - b[:2]) < 0.019 and abs(a[2] - b[2] - 0.05) < 0.009

    def retry(self):
        self.attempts += 1
        self.go("choose")

    # ---------------- main ----------------
    def act(self, obs):
        self.t = float(obs["t"])
        self.update_blocks(obs)
        q = np.array(obs["qpos"][:7], float)
        qvel = np.array(obs["qvel"], float)
        site = np.array(obs["grasp_site_pos"], float)
        if self.q_ik is None:
            self.q_ik = np.array(obs["arm_target"], float)
            self.cmd_p = site.copy()
            R = obs["grasp_site_mat"]
            self.cmd_psi = float(np.arctan2(R[1, 0], R[0, 0]))
            self.go("choose")

        tgt = self.blocks[self.target]["pos"].copy()
        dst = self.blocks[self.dest]["pos"].copy()

        if self.state == "choose":
            self.psi = self.choose_grasp_psi()
            self.last_psi = self.psi
            self.go("above")

        st = self.state
        el = self.t - self.t_state
        prev_p, prev_psi = self.cmd_p.copy(), self.cmd_psi

        if st == "above":
            # fingers part-curled: shorter reach past the cube (bin rims, neighbours)
            self.closure += np.clip(self.PRE_CURL - self.closure, -2.5 * self.dt, 2.5 * self.dt)
            g = self.grasp_point(tgt, self.psi)
            goal = np.array([g[0], g[1], max(self.TRAVEL_Z, tgt[2] + 0.08)])
            if self.cmd_p[2] < goal[2] - 0.03 and np.linalg.norm(goal[:2] - self.cmd_p[:2]) > 0.012:
                # climb straight up before travelling
                self.move(np.array([self.cmd_p[0], self.cmd_p[1], goal[2]]), self.cmd_psi, 0.25)
            elif self.move(goal, self.psi, 0.35) and abs(self.closure - self.PRE_CURL) < 1e-3 \
                    and (self.settled(site, qvel, 0.012) or el > 3.0):
                self.go("descend")
        elif st == "descend":
            goal = self.grasp_point(tgt, self.psi)
            err_xy = np.linalg.norm(site[:2] - goal[:2])
            zgoal = goal[2]
            if err_xy > 0.011 and self.cmd_p[2] < tgt[2] + 0.07 and el < 3.0:
                goal[2] = max(self.cmd_p[2], tgt[2] + 0.02)
            self.move(goal, self.psi, 0.15)
            low = self.cmd_p[2] < zgoal + 0.002
            if low and ((self.settled(site, qvel, 0.006) and err_xy < 0.005 and el > 0.3) or el > 2.8):
                self.go("close")
            elif el > 4.5:
                self.go("close")
        elif st == "close":
            rate = 1.6 if self.closure < 0.5 else 1.2
            self.closure = min(1.0, self.closure + rate * self.dt)
            if self.closure >= 1.0:
                self.count += 1
                if self.count > 7:
                    self.lift_p = np.array([self.cmd_p[0], self.cmd_p[1],
                                            max(self.TRAVEL_Z + 0.01, self.cmd_p[2] + 0.09)])
                    self.go("lift")
        elif st == "lift":
            if self.move(self.lift_p, self.cmd_psi, 0.2) and (self.settled(site, qvel, 0.012) or el > 1.5):
                if np.linalg.norm(tgt - site) < 0.045:
                    delta = wrap(self.cmd_psi - self.blocks[self.target]["yaw"])
                    self.psi_place = self.choose_place_psi(self.cmd_psi, delta)
                    self.go("carry")
                else:
                    self.retry()
        elif st in ("carry", "lower"):
            if np.linalg.norm(tgt - site) > 0.055:
                self.retry()
            else:
                off = site - tgt          # where the hand is relative to the held cube
                dst = dst + self.place_off
                exy = np.linalg.norm(tgt[:2] - dst[:2])
                if st == "carry":
                    goal = np.array([dst[0], dst[1], dst[2] + 0.072]) + off
                    travel = max(self.TRAVEL_Z, dst[2] + 0.11)
                    if exy > 0.035:
                        goal[2] = max(goal[2], travel)
                    self.move(goal, self.psi_place, 0.25)
                    ok = exy < 0.008 and tgt[2] < dst[2] + 0.084 and np.max(np.abs(qvel[:7])) < 0.3 \
                        and abs(wrap(self.psi_place - self.cmd_psi)) < 0.02
                    if ok or el > 5.0:
                        self.go("lower")
                        self.zhist = []
                else:
                    want_z = dst[2] + 0.047
                    if exy > 0.008 and tgt[2] < dst[2] + 0.066 and el < 3.5:
                        want_z = dst[2] + 0.062   # line up first, above the top face
                    goal = np.array([dst[0], dst[1], want_z]) + off
                    self.move(goal, self.psi_place, 0.06)
                    self.zhist.append(tgt[2])
                    resting = tgt[2] < dst[2] + 0.0525 and exy < 0.01 and self.blocks[self.target]["speed"] < 0.03
                    stalled = len(self.zhist) > 30 and tgt[2] < dst[2] + 0.058 and exy < 0.012 \
                        and self.zhist[-25] - tgt[2] < 0.0008
                    self.count = self.count + 1 if (resting or stalled) else 0
                    if self.count >= 3 or el > 5.0:
                        # let go: put the finger targets just behind where the fingers
                        # actually are, so they do not push the cube as the thumb leaves
                        hand = np.array(obs["qpos"][7:], float)
                        touch = 0.5 * min(hand[3], hand[5]) / 1.5
                        self.closure = float(np.clip(touch - 0.07, 0.0, 0.4))
                        self.go("open")
        elif st == "open":
            if el > 0.2:
                self.closure = max(0.0, self.closure - 1.5 * self.dt)
            if self.closure <= 0.0:
                self.retreat_p = np.array([self.cmd_p[0], self.cmd_p[1],
                                           max(self.TRAVEL_Z + 0.02, self.cmd_p[2] + 0.07)])
                self.go("retreat")
        elif st == "retreat":
            if self.move(self.retreat_p, self.cmd_psi, 0.12) and el > 0.8:
                self.go("verify")
        elif st == "verify":
            still = self.blocks[self.target]["speed"] < 0.02 or el > 1.8
            if not self.stacked() and el > 0.6 and still and tgt[2] > self.r.table_height:
                self.retry()
            elif el > 2.5 and tgt[2] > self.r.table_height:
                # looks stacked but the episode goes on: the sensed positions must be
                # off somewhat, so place again a little to one side
                k = self.nudges % 4
                self.place_off = 0.012 * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]][k], float)
                self.nudges += 1
                self.retry()

        # ---- IK and joint-space integral correction for servo sag ----
        # drift slowly toward the posture that was checked for collisions when planning
        q_new, _, _ = self.ik(self.cmd_p, self.cmd_psi, self.q_ik, rest=0.008, push_max=0.006,
                              q_rest=self.q_rest)
        big = np.max(np.abs(q_new - self.q_ik))
        if big > 0.07:     # the arm cannot follow that fast: slow the Cartesian motion down too
            f = 0.07 / big
            q_new = self.q_ik + f * (q_new - self.q_ik)
            self.cmd_p = prev_p + max(f, 0.2) * (self.cmd_p - prev_p)
            self.cmd_psi = wrap(prev_psi + max(f, 0.2) * wrap(self.cmd_psi - prev_psi))
        steady = np.abs(q_new - self.q_ik) < 0.012
        self.q_ik = q_new
        err = self.q_ik - q
        # integrate while the joint is meant to be nearly still; always allow unwinding
        use = steady | (err * self.q_int < 0)
        self.q_int = np.clip(self.q_int + 0.08 * np.clip(err, -0.05, 0.05) * use, -0.15, 0.15)
        cmd = np.clip(self.q_ik + self.q_int, self.r.arm_lower, self.r.arm_upper)
        return np.r_[cmd, self.closure]
