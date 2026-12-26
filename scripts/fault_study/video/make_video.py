"""The two-fault video, drawn from the recorded motion. The labels use a macOS system font.

    make_video.py results/robustness/recordings/p29 320006 OUT.mp4 [--still] [--blender FRAMES_DIR]

With --blender the pictures come from render_run.py (FRAMES_DIR/<version>_<condition>/0000.png ...) instead of MuJoCo.

Same program, same layout, side by side: sensor correction on (left) and off (right). First the soft elbow, then a real shoulder
sensor error. Everything shown is read from the recordings: poses, the sensor error the program assumes, and how high the hand
really is when the program believes that it touched the table.
"""

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dexcoder  # noqa: F401  (selects the GL backend before MuJoCo loads)
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from dexcoder.tasks import TaskEnv

DATA = Path(__file__).resolve().parents[3] / "results/robustness"
W, H, FPS, SPEED = 1920, 1080, 30, 2.0
PW, PH, TOP, GAP = 936, 700, 150, 16  # one picture, and where it starts
BG, INK, SOFT, GREEN, RED, AMBER, PANEL = (13, 20, 33), (240, 244, 250), (150, 163, 184), (74, 206, 150), (244, 105, 95), (250, 190, 80), (24, 34, 52)
LOOK = "Simulation, rendered in Blender." if "--blender" in sys.argv else "MuJoCo simulation."
CASES = (("soft", "Fault 1: a soft elbow", "The motor is weak, all sensors are correct"), ("shoulder", "Fault 2: a wrong shoulder sensor", "The sensor reads 8 degrees off"))
VERSIONS = (("original", "Sensor correction ON"), ("off", "Sensor correction OFF"))


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", size)
    try:
        f.set_variation_by_name("Bold" if bold else "Regular")
    except (OSError, ValueError):
        pass
    return f


def scene() -> tuple[mujoco.MjModel, mujoco.MjvCamera]:
    m = TaskEnv("sort").model
    m.vis.global_.offwidth, m.vis.global_.offheight = PW, PH
    m.vis.quality.offsamples, m.vis.quality.shadowsize = 8, 8192
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.27, -0.17, 0.90)
    cam.distance, cam.azimuth, cam.elevation = 1.18, 142, -24
    return m, cam


def pictures(args: tuple[str, str, list[int]]) -> list[np.ndarray]:
    """The robot at the given recorded steps."""
    path, _, steps = args
    m, cam = scene()
    d, out = mujoco.MjData(m), []
    with np.load(path) as z:
        qpos = z["qpos"]
    with mujoco.Renderer(m, PH, PW) as r:
        for s in steps:
            d.qpos[:] = qpos[s]
            mujoco.mj_forward(m, d)
            r.update_scene(d, cam)
            out.append(r.render())
    return out


def rendered(folder: Path, frames: list[int]) -> list[np.ndarray]:
    """Pictures drawn by Blender. After the end of an episode its last picture stays."""
    last = max(int(f.stem) for f in folder.glob("[0-9]*.png"))
    pics = {i: np.asarray(Image.open(folder / f"{i:04d}.png").convert("RGB")) for i in {min(f, last) for f in frames}}
    return [pics[min(f, last)] for f in frames]


def draw(case: int, pics: list[np.ndarray], infos: list[dict], t: float) -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    g = ImageDraw.Draw(im)
    g.text((GAP + 8, 22), CASES[case][1], INK, font(52, True))
    g.text((GAP + 8, 90), CASES[case][2] + ". Same program, same layout. " + LOOK, SOFT, font(30))
    clock = f"{t:4.1f} s   shown at {SPEED:g}x"
    g.text((W - GAP - 8 - g.textlength(clock, font(28)), 36), clock, SOFT, font(28))
    for k, (pic, info) in enumerate(zip(pics, infos, strict=True)):
        x = GAP + k * (PW + GAP)
        im.paste(Image.fromarray(pic), (x, TOP))
        label = VERSIONS[k][1]
        w = g.textlength(label, font(32, True))
        g.rounded_rectangle((x + 16, TOP + 16, x + 48 + w, TOP + 72), 12, BG)
        g.text((x + 32, TOP + 25), label, INK, font(32, True))
        y = TOP + PH + 14
        g.rounded_rectangle((x, y, x + PW, H - 16), 14, PANEL)
        g.text((x + 24, y + 18), "Sensor error the program corrects for", SOFT, font(26))
        g.text((x + 24, y + 50), info["assumed"], info["color"], font(46, True))
        g.text((x + 24, y + 120), info["note"], INK if info["note_on"] else SOFT, font(27))
        if info["result"]:
            text, color = info["result"]
            w = g.textlength(text, font(40, True))
            g.rounded_rectangle((x + PW - w - 64, TOP + PH - 92, x + PW - 16, TOP + PH - 20), 14, color)
            g.text((x + PW - w - 40, TOP + PH - 82), text, BG, font(40, True))
    return np.asarray(im)


def end_card(numbers: list[tuple[str, float, float]], notes: list[str]) -> np.ndarray:
    im = Image.new("RGB", (W, H), BG)
    g = ImageDraw.Draw(im)
    g.text((120, 90), "All 34 programs with this kind of correction", INK, font(60, True))
    g.text((120, 172), "Tasks solved, 50 layouts per program", SOFT, font(34))
    g.text((700, 172), "Correction ON", AMBER, font(34, True))
    g.text((980, 172), "Correction OFF", GREEN, font(34, True))
    for i, (name, on, off) in enumerate(numbers):
        y = 270 + i * 180
        g.text((120, y + 34), name, INK, font(42, True))
        for k, (value, color) in enumerate(((on, AMBER), (off, GREEN))):
            g.rounded_rectangle((700, y + k * 62, 700 + 9.6 * value, y + k * 62 + 50), 8, color)
            g.text((716 + 9.6 * value, y + k * 62 + 4), f"{value:.1f}%", INK, font(36, True))
    for i, line in enumerate(notes):
        g.text((120, 840 + 50 * i), line, SOFT, font(32))
    return np.asarray(im)


def info_at(z: dict, row: dict, condition: str, t: float) -> dict:
    now = [a for a in z["assumed"] if a[0] <= t + 1e-6]
    value = now[-1][1:] if len(now) else np.zeros(7)
    worst = float(value[np.argmax(np.abs(value))])
    wrong = abs(worst) >= 2 and condition != "shoulder"
    seen = [b for b in row["beliefs"] if b["t"] <= t + 1e-6]
    note, on = "", False
    if seen:
        b = seen[-1]
        note = f"At {b['t']:.1f} s it believed it touched the table. " + ("It did." if b["really_touching"] else f"The hand was {max(0, b['hand_height_mm']):.0f} mm above it.")
        on = t - b["t"] < 3.0
    over = t >= row["time"] - 1e-6
    ok = row["outcome"] == "success"
    why = {"timeout": "Out of time", "dropped": "Pushed a cube off the table"}.get(row["outcome"], "Failed")
    return {"assumed": "none" if abs(worst) < 0.05 else f"{abs(worst):.1f} degrees" + (" (wrong: the sensor is fine)" if wrong else ""), "color": INK if abs(worst) < 0.05 else RED if wrong else GREEN if condition == "shoulder" and abs(abs(worst) - 8) < 1 else AMBER,
            "note": note, "note_on": on, "result": (("Solved", GREEN) if ok else (why, RED)) if over else None}


def main() -> int:
    rec, layout, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    rows = {(r["version"], r["condition"]): r for r in json.loads((DATA / f"{rec.name}_summary.json").read_text()) if r["seed"] == layout}
    plan, jobs, blender = [], [], {}
    for c, _, _ in CASES:
        length = max(rows[v, c]["time"] for v, _ in VERSIONS) + 2.0 * SPEED
        ts = np.arange(0, length, SPEED / FPS)
        if "--still" in sys.argv:
            ts = np.array([rows["original", c]["beliefs"][0]["t"] + 0.3, length])
        z = {}
        for v, _ in VERSIONS:
            path = rec / f"{v}_{c}_{layout}.npz"
            with np.load(path) as f:
                z[v] = {k: f[k] for k in ("t", "assumed")}
            steps = [int(np.clip(np.searchsorted(z[v]["t"], t + 1e-6) - 1, 0, len(z[v]["t"]) - 1)) for t in ts]
            if "--blender" in sys.argv:
                folder = Path(sys.argv[sys.argv.index("--blender") + 1]) / f"{v}_{c}"
                blender[c, v] = rendered(folder, [round(t * FPS / SPEED) for t in ts])
                assert max(int(f.stem) for f in folder.glob("[0-9]*.png")) == int(np.ceil(z[v]["t"][-1] * FPS / SPEED - 1e-6)), f"{folder} is not finished"
                continue
            chunks = [list(x) for x in np.array_split(steps, 4) if len(x)]
            jobs += [(str(path), v, x) for x in chunks]
            plan.append((c, v, len(chunks)))
        plan.append((c, ts, z))
    with ProcessPoolExecutor(8) as pool:
        done = iter(list(pool.map(pictures, jobs)))
    frames, pics = [], dict(blender)
    for item in plan:
        if isinstance(item[2], int):
            pics[item[0], item[1]] = [p for _ in range(item[2]) for p in next(done)]
            continue
        c, ts, z = item
        case = [x[0] for x in CASES].index(c)
        for i, t in enumerate(ts):
            frames.append(draw(case, [pics[c, v][i] for v, _ in VERSIONS], [info_at(z[v], rows[v, c], c, min(t, rows[v, c]["time"])) for v, _ in VERSIONS], min(t, max(rows[v, c]["time"] for v, _ in VERSIONS))))
    # The last picture: all programs, from the same files as the numbers in the README
    measured, study, key = (json.loads((DATA / f).read_text()) for f in ("correction_off/measured.json", "scores/study.json", "prediction/key.json"))
    solved = {n: np.array([c[n]["success"] for c in measured.values()], bool) for n in ("original healthy", "off healthy", "original soft", "off soft", "off wrong shoulder")}
    solved["original wrong shoulder"] = np.array([[int(x) for x in study["scores"][key[p]["program"]]["wrong_shoulder_sensor"]["per_layout"]] for p in measured], bool)
    rate = {n: 100 * a.mean() for n, a in solved.items()}
    s = solved
    full = s["original healthy"] & s["off healthy"] & ~s["original soft"] & s["off soft"] & s["original wrong shoulder"] & ~s["off wrong shoulder"]
    mine = full[list(measured).index(rec.name)]
    card = end_card([("Healthy robot", rate["original healthy"], rate["off healthy"]), ("Soft elbow", rate["original soft"], rate["off soft"]), ("Wrong shoulder sensor", rate["original wrong shoulder"], rate["off wrong shoulder"])],
                    [f"The example is chosen: both outcomes flip like this in {mine.sum()} of this program's {mine.size} layouts", f"and in {full.sum():,} of {full.size:,} layouts over all programs.", ("MuJoCo simulation, rendered in Blender" if blender else "MuJoCo simulation") + ", Unitree G1. The programs were written by Claude Sonnet 5.6."])
    frames += [card] * (1 if "--still" in sys.argv else int(5 * FPS))
    if "--still" in sys.argv:
        for i, f in enumerate(frames):
            Image.fromarray(f).save(out.with_name(f"{out.stem}_{i}.png"))
        return 0
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    print(out, f"{len(frames) / FPS:.1f} s", p.wait())
    return 0


if __name__ == "__main__":
    sys.exit(main())
