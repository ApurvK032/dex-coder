"""The picture shown when the repository link is shared (1280 x 640).

    render_blender.py SCENE.npz STILL.png --time 3.32 --size 2560 1280 --samples 128 --eye 1.50 -0.45 1.30 --look 0.1 -0.40 0.985 --lens 38
    make_social_preview.py STILL.png docs/media/social_preview.png

SCENE is original_soft on layout 320006, at the moment when the program reports that it touched the table. The four numbers are
computed from results/robustness/controllers.csv.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA = Path(__file__).resolve().parents[3] / "results/robustness"
WARNED_ABOUT = ("limp_index_finger", "wrong_shoulder_sensor", "late_commands")
EXAM = ("limp_middle_finger", "jammed_middle_finger", "wrong_wrist_sensor", "slippery", "soft_elbow")
W, H, X = 1280, 640, 56
INK, SOFT, GREEN, RED = (244, 247, 252), (186, 196, 212), (84, 214, 160), (255, 128, 116)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", size)
    f.set_variation_by_name("Bold" if bold else "Regular")
    return f


def rate(group: str, faults: tuple) -> float:
    with (DATA / "controllers.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["group"] == group]
    return 100 * float(np.mean([int(r[k]) / int(r["layouts_per_condition"]) for r in rows for k in faults]))


def main() -> int:
    still = np.asarray(Image.open(sys.argv[1]).convert("RGB").resize((W, H), Image.LANCZOS), float)
    keep = np.clip((np.arange(W) - 470) / 330, 0, 1) ** 1.3  # dark on the left for the words, untouched on the right
    keep = 0.05 + 0.95 * keep[None, :, None]
    im = Image.fromarray((still * keep + np.array([11, 17, 28]) * (1 - keep)).astype(np.uint8))
    g = ImageDraw.Draw(im)
    g.text((X, 40), "dex-coder", INK, font(64, True))
    for i, line in enumerate(("We warned an AI coding agent", "about three robot faults.")):
        g.text((X, 132 + 46 * i), line, INK, font(37))
    shown = []
    for y, title, faults, color in ((248, "On those three faults, its programs got better", WARNED_ABOUT, GREEN),
                                    (386, "On five other faults, they got worse", EXAM, RED)):
        a, b = f"{rate('normal', faults):.0f}%", f"{rate('warned', faults):.0f}%"
        shown += [a, b]
        g.text((X, y), title, INK, font(25, True))
        g.text((X, y + 32), a, SOFT, font(72, True))
        x = X + g.textlength(a, font(72, True)) + 22
        g.line((x, y + 77, x + 48, y + 77), SOFT, 7)
        g.polygon(((x + 42, y + 59), (x + 70, y + 77), (x + 42, y + 95)), SOFT)
        g.text((x + 92, y + 32), b, color, font(72, True))
    g.text((X, 518), "Average success of 20 programs each: standard vs. warned.", SOFT, font(21))
    g.text((X, 546), "By Claude Sonnet 5.6. A soft elbow drove the drop.", SOFT, font(21))
    g.text((X, 590), "Simulation (MuJoCo), rendered in Blender", SOFT, font(19))
    im.save(sys.argv[2], optimize=True)
    print(sys.argv[2], *shown, round(Path(sys.argv[2]).stat().st_size / 1e6, 2), "MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
