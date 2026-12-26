"""Draw every video frame of one recorded episode in Blender. Can be stopped and started again: finished frames are kept.

    python render_run.py SCENE.npz OUT_DIR [--samples 48] [--only 40 200] [--part 0 2]

Frame i shows time i * SPEED / FPS. Poses are the recorded ones (25 per second); between two of them the motion is a straight line.
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from render_blender import build, stage

FPS, SPEED = 30, 2.0  # as in make_video.py
VIEW = {"eye": (1.50, -0.70, 1.52), "look": (0.17, -0.045, 0.955), "lens": 44, "focus": (0.24, -0.12, 0.85), "fstop": 8.0}


def animate(objects, data):
    """Every recorded pose becomes a key at its own time, so Blender can also blur the motion like a camera does."""
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    frames = data["t"] * FPS / SPEED
    for i, ob in enumerate(objects):
        ob.rotation_mode = "QUATERNION"
        pos, rot = data["pos"][:, i], data["rot"][:, i]
        still = np.ptp(pos, axis=0).max() < 1e-6 and np.ptp(rot, axis=0).max() < 1e-6
        last = None
        for s in range(1 if still else len(frames)):
            q = Matrix(rot[s].reshape(3, 3).tolist()).to_quaternion()
            if last is not None and q.dot(last) < 0:
                q.negate()
            ob.location, ob.rotation_quaternion, last = pos[s].tolist(), q, q
            if not still:
                ob.keyframe_insert("location", frame=float(frames[s]))
                ob.keyframe_insert("rotation_quaternion", frame=float(frames[s]))
    return int(np.ceil(frames[-1] - 1e-6))


def battery_low():
    text = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    level = re.search(r"(\d+)%", text)
    return "discharging" in text and level is not None and int(level[1]) < 15


def main():
    a = argparse.ArgumentParser()
    a.add_argument("scene")
    a.add_argument("out", type=Path)
    a.add_argument("--samples", type=int, default=48)
    a.add_argument("--only", type=int, nargs="+")
    a.add_argument("--part", type=int, nargs=2, default=(0, 1), help="this process draws every n-th frame: k n")
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objects, data = build(a.scene)
    last = animate(objects, data)
    scene = stage(size=(936, 700), samples=a.samples, **VIEW)
    # Every frame is drawn from scratch. With reused data, a part that had just stopped moving came out too dark (Blender 5.3.1).
    scene.render.use_persistent_data = False
    scene.render.use_motion_blur, scene.render.motion_blur_shutter = True, 0.5
    todo = a.only or range(a.part[0], last + 1, a.part[1])
    start, n = time.time(), 0
    for f in todo:
        final = a.out / f"{f:04d}.png"
        if final.exists():
            continue
        scene.frame_set(f)
        scene.render.filepath = str(a.out / f"part_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
        os.replace(scene.render.filepath, final)
        n += 1
        if n % 10 == 0 and battery_low():
            print("STOPPED: battery below 15%. Start again to go on.", flush=True)
            sys.exit(3)
        if n % 25 == 0 or a.only:
            print(f"DONE {n} frames, {(time.time() - start) / n:.2f} s each, last frame number {last}", flush=True)
    print("FINISHED", a.out.name, "frames 0 to", last, flush=True)


if __name__ == "__main__":
    main()
