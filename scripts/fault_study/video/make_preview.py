"""The short moving preview on the README: the same recorded episodes and Blender frames as the video, faster and smaller.

    make_preview.py results/robustness/recordings/p29 320006 FRAMES_DIR OUT.webp

FRAMES_DIR comes from render_run.py (<version>_<condition>/0000.png ...). All words on the pictures are chosen from the recording:
when the program says that it touched the table, how high the hand really was, and which sensor error it corrects for.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA = Path(__file__).resolve().parents[3] / "results/robustness"
FPS, SPEED = 30, 2.0  # of the Blender frames, as in render_run.py
STEP, DELAY_MS, HOLD_MS = 5, 80, 2000  # every 5th frame, shown for 80 ms: about 4 times real speed
CROP = (120, 40, 850, 700)  # the robot and the table
W, PW, PH, GAP, TOP, FOOT = 880, 436, 394, 8, 50, 46
BG, INK, SOFT, GREEN, RED, PANEL = (13, 20, 33), (240, 244, 250), (150, 163, 184), (74, 206, 150), (255, 120, 108), (24, 34, 52)
CASES = (("soft", "Fault 1: soft elbow, sensors are fine"), ("shoulder", "Fault 2: shoulder sensor reads 8° wrong"))
VERSIONS = (("original", "Correction ON"), ("off", "Correction OFF"))
QUALITY = 72


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", size)
    f.set_variation_by_name("Bold" if bold else "Regular")
    return f


def words(row: dict, assumed: np.ndarray, version: str, condition: str, t: float) -> tuple[str, tuple]:
    said = [b for b in row["beliefs"] if b["t"] <= t + 1e-6]
    if not said:
        return "Lowers the hand to feel for the table", SOFT
    first = said[0]
    now = [a for a in assumed if a[0] <= t + 1e-6]
    value = float(np.abs(now[-1][1:]).max()) if len(now) else 0.0
    if t - first["t"] < 3.0:
        return ("Touched the table", INK) if first["really_touching"] else (f"Reports a touch {first['hand_height_mm']:.0f} mm above the table", RED)
    if version == "off":
        return ("Ignores the false alarm", GREEN) if condition == "soft" else ("Leaves the real error uncorrected", RED)
    if value < 0.05:
        return "No correction", SOFT
    return (f"“Corrects” {value:.1f}° that was never wrong", RED) if condition == "soft" else (f"Corrects the real error: {value:.1f}°", GREEN)


def main() -> int:
    rec, layout, frames, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    rows = {(r["version"], r["condition"]): r for r in json.loads((DATA / f"{rec.name}_summary.json").read_text()) if r["seed"] == layout}
    pictures, times = [], []
    for case, (c, title) in enumerate(CASES):
        assumed = {v: np.load(rec / f"{v}_{c}_{layout}.npz")["assumed"] for v, _ in VERSIONS}
        last = {v: max(int(f.stem) for f in (frames / f"{v}_{c}").glob("[0-9]*.png")) for v, _ in VERSIONS}
        end = max(last.values())
        for i in [*range(0, end, STEP), end]:
            im = Image.new("RGB", (W, TOP + PH + FOOT), BG)
            g = ImageDraw.Draw(im)
            g.text((10, 10), title, INK, font(24, True))
            note = "Same program, same layout. Simulation."
            g.text((W - 10 - g.textlength(note, font(17)), 16), note, SOFT, font(17))
            for k, (v, label) in enumerate(VERSIONS):
                x, row, j = k * (PW + GAP), rows[v, c], min(i, last[v])
                im.paste(Image.open(frames / f"{v}_{c}" / f"{j:04d}.png").convert("RGB").crop(CROP).resize((PW, PH), Image.LANCZOS), (x, TOP))
                w = g.textlength(label, font(19, True))
                g.rounded_rectangle((x + 10, TOP + 10, x + 32 + w, TOP + 42), 7, BG)
                g.text((x + 21, TOP + 14), label, INK, font(19, True))
                text, color = words(row, assumed[v], v, c, j * SPEED / FPS)
                g.rectangle((x, TOP + PH, x + PW, TOP + PH + FOOT), PANEL)
                g.text((x + 12, TOP + PH + 11), text, color, font(20, True))
                if j == last[v]:
                    ok = row["outcome"] == "success"
                    text = "Solved" if ok else {"timeout": "Failed: out of time", "dropped": "Failed: cube off the table"}[row["outcome"]]
                    w = g.textlength(text, font(24, True))
                    g.rounded_rectangle((x + PW - w - 38, TOP + PH - 54, x + PW - 10, TOP + PH - 12), 9, GREEN if ok else RED)
                    g.text((x + PW - w - 24, TOP + PH - 48), text, BG, font(24, True))
            pictures.append(np.asarray(im))
            times.append(HOLD_MS if i == end else DELAY_MS)
    first, *rest = (Image.fromarray(p) for p in pictures)
    first.save(out, save_all=True, append_images=rest, duration=times, loop=0, quality=QUALITY, method=4)
    print(out, len(pictures), "pictures,", sum(times) / 1000, "s,", round(out.stat().st_size / 1e6, 1), "MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
