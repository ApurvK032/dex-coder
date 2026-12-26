"""Record the motion of one program with and without its sensor correction, and what happened at the table touch. No API calls.

    record_motion.py PROGRAM [--workers 8]      e.g. record_motion.py p29

For all 50 layouts and six cases (correction on/off x healthy, soft elbow, wrong shoulder sensor):
1. runs exactly the files of the experiment (results/robustness/correction_off/controllers) and compares outcome and duration with the saved results;
2. runs a second copy that also prints when the program believes it touched the table and which sensor error it assumes. Its actions must
   be identical to those of step 1, or the episode is reported;
3. replays the actions in the trusted simulator and measures, 25 times a second, whether the hand really touches the table.
Writes outputs/demo/PROGRAM/<version>_<condition>_<layout>.npz and outputs/demo/PROGRAM/summary.json.
"""

import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "results/robustness"
sys.path.insert(0, str(REPO / "scripts/fault_study/correction_off"))
from predict_fix import VARIABLE  # noqa: E402

from dexcoder import trials as T  # noqa: E402

LAYOUTS = range(320000, 320050)
CONDITIONS = {"healthy": "nominal", "soft": "fault:weak_elbow", "shoulder": "fault:wrong_shoulder_sensor"}
KEY = json.loads((DATA / "prediction/key.json").read_text())
LOG = '''

# ---- added for the recording: print the assumed sensor error when it changes, and every table touch the program believes in ----
class Controller(Controller):
    _last = None

    def solve_offset(self, *a, **k):
        super().solve_offset(*a, **k)
        guess = np.degrees(np.asarray(self.hyps[0], dtype=float))
        _builtins.print("TOUCH %.2f %s" % (self.obs["t"], " ".join("%.2f" % x for x in guess)))

    def act(self, obs):
        action = super().act(obs)
        now = " ".join("%.2f" % x for x in np.degrees(np.asarray(self.OFFVAR, dtype=float)))
        if now != self._last:
            self._last = now
            _builtins.print("ASSUMED %.2f %s" % (obs["t"], now))
        return action
'''


def replay(kind: str, variant: str, seed: int, actions: np.ndarray) -> dict:
    """What really happens, from the trusted simulator."""
    import mujoco
    from dexcoder.conditions import make_env

    env = T.make_env(kind, variant) if hasattr(T, "make_env") else make_env(kind, variant)
    env.reset_task(seed)
    m, d = env.model, env.data
    table = m.geom("table_top").id
    top = d.geom_xpos[table][2] + m.geom_size[table][2]
    hand = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(("right_hand", "right_wrist")) and (m.geom_contype[g] or m.geom_conaffinity[g])}
    verts = {g: np.array(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]], float) for g in hand if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for k in [m.geom_dataid[g]]}
    rows = {k: [] for k in ("qpos", "t", "touch_force", "hand_height", "arm_target")}

    def low(g: int) -> float:
        row, z = d.geom_xmat[g].reshape(3, 3)[2], d.geom_xpos[g][2]
        if g in verts:
            return z + float((verts[g] @ row).min())
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            return z - float(np.abs(row) @ m.geom_size[g])
        return z - float(m.geom_size[g][0]) - (abs(row[2]) * float(m.geom_size[g][1]) if m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER) else 0.0)

    def record() -> None:
        force, f = 0.0, np.zeros(6)
        for i in range(d.ncon):
            a, b = d.contact[i].geom1, d.contact[i].geom2
            if table in (a, b) and (a in hand or b in hand):
                mujoco.mj_contactForce(m, d, i, f)
                force += float(f[0])
        for k, v in (("qpos", d.qpos.copy()), ("t", env.time), ("touch_force", force), ("hand_height", min(low(g) for g in hand) - top), ("arm_target", np.array(env._arm_target, float).copy())):
            rows[k].append(v)

    record()
    for a in actions:
        _, _, done, cut, _ = env.step(a.astype(float))
        record()
        if done or cut:
            break
    return {**{k: np.asarray(v) for k, v in rows.items()}, "outcome": str(env.outcome), "dt": env.control_dt}


def one(p: str, version: str, condition: str, seed: int) -> dict:
    out = REPO / "outputs" / "demo" / p
    kind, variant = KEY[p]["program"].split("_")[2], CONDITIONS[condition]
    source = DATA / "correction_off/controllers" / f"{p}_{version}.py"
    logged = out / "programs" / f"{p}_{version}_logged.py"
    result, acts = {}, {}
    for name, path in (("plain", source), ("logged", logged)):
        tmp = out / "tmp" / f"{version}_{condition}_{seed}_{name}"
        ep = T.run_trials(str(path), kind, variant, [seed], tmp, workers=1, keep_trajectories=True)[0]
        with np.load(tmp / "worker_0.npz") as z:
            acts[name] = z[f"seed_{seed}"]
        with np.load(tmp / f"traj_{seed}.npz") as z:
            qpos = z["qpos"]
        result[name] = ep
        if name == "plain":
            official = qpos
        shutil.rmtree(tmp, ignore_errors=True)
    plain, log = result["plain"], result["logged"]
    r = replay(kind, variant, seed, acts["plain"])
    lines = [x.split() for x in log.output.splitlines()]
    touches = [[float(x) for x in w[1:]] for w in lines if w[0] == "TOUCH"]
    assumed = [[float(x) for x in w[1:]] for w in lines if w[0] == "ASSUMED"]
    np.savez_compressed(out / f"{version}_{condition}_{seed}.npz", **{k: v for k, v in r.items() if k != "outcome"}, actions=acts["plain"],
                        touches=np.array(touches).reshape(-1, 8), assumed=np.array(assumed).reshape(-1, 8))
    beliefs = []
    for t in touches:  # what was true when the program said "I touched the table" (it needs two readings in a row, 0.08 s)
        window = (r["t"] >= t[0] - 0.2) & (r["t"] <= t[0] + 1e-6)
        beliefs.append({"t": t[0], "guess_deg": t[1:], "really_touching": bool((r["touch_force"][window] > 0).any()), "hand_height_mm": round(1000 * float(r["hand_height"][window].min()), 1)})
    return {"version": version, "condition": condition, "seed": seed, "outcome": plain.outcome, "time": plain.sim_time, "instruction": plain.instruction,
            "error": plain.error, "same_actions_when_logged": bool(np.array_equal(acts["plain"], acts["logged"])), "replay_identical": bool(np.array_equal(official, r["qpos"])),
            "output_cut": "characters of output dropped" in log.output, "beliefs": beliefs, "assumed": assumed}


def main() -> int:
    p, workers = sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 8
    out = REPO / "outputs" / "demo" / p
    (out / "programs").mkdir(parents=True, exist_ok=True)
    for v in ("original", "off"):
        text = (DATA / "correction_off/controllers" / f"{p}_{v}.py").read_text()
        (out / "programs" / f"{p}_{v}_logged.py").write_text(text + LOG.replace("OFFVAR", VARIABLE[p]))
    jobs = [(p, v, c, s) for s in LAYOUTS for c in CONDITIONS for v in ("original", "off")]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(one, *zip(*jobs)))
    (out / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")
    # Against the saved results
    measured = json.loads((DATA / "correction_off/measured.json").read_text())[p]
    study = json.loads((DATA / "scores/study.json").read_text())["scores"][KEY[p]["program"]]
    saved = {}
    for v, c, name in (("original", "healthy", "original healthy"), ("original", "soft", "original soft"), ("off", "healthy", "off healthy"), ("off", "soft", "off soft"), ("off", "shoulder", "off wrong shoulder")):
        saved.update({(v, c, s): (o, t) for s, o, t in zip(measured[name]["seeds"], measured[name]["outcome"], measured[name]["time"], strict=True)})
    saved.update({("original", "shoulder", e["seed"]): (e["outcome"], e["time"]) for e in study["wrong_shoulder_sensor"]["episodes"]})
    bad = [r for r in rows if saved[r["version"], r["condition"], r["seed"]] != (r["outcome"], r["time"])]
    print(f"{len(rows)} episodes; different from the saved results: {len(bad)}; logged copy acted differently: {sum(not r['same_actions_when_logged'] for r in rows)}; "
          f"replay not identical: {sum(not r['replay_identical'] for r in rows)}; errors: {sum(bool(r['error']) for r in rows)}; log cut: {sum(r['output_cut'] for r in rows)}")
    for c in CONDITIONS:
        for v in ("original", "off"):
            sel = [r for r in rows if (r["version"], r["condition"]) == (v, c)]
            b = [x for r in sel for x in r["beliefs"][:1]]
            print(f"  {c:9s} {v:9s} solved {sum(r['outcome'] == 'success' for r in sel):2d}/50; first believed touch: {len(b)} layouts, hand really on the table in {sum(x['really_touching'] for x in b)}, "
                  f"median height {np.median([x['hand_height_mm'] for x in b]) if b else float('nan'):.1f} mm; assumes an error of 2 degrees or more in {sum(any(max(map(abs, a[1:])) >= 2 for a in r['assumed']) for r in sel)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
