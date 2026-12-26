"""The picture shown when the repository link is shared (1280 x 640).

    render_blender.py SCENE.npz STILL.png --time 3.32 --size 2560 1280 --samples 128 --eye 1.50 -0.45 1.30 --look 0.1 -0.40 0.985 --lens 38
    make_social_preview.py STILL.png docs/media/social_preview.png

SCENE is original_soft on layout 320006, at the moment when the program reports that it touched the table. The two numbers are computed
from results/robustness/controllers.csv.
"""

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

DATA = Path(__file__).resolve().parents[3] / "results/robustness"
EXAM = ("limp_middle_finger", "jammed_middle_finger", "wrong_wrist_sensor", "slippery", "soft_elbow")
W, H, X = 1280, 640, 56
INK, SOFT, GREEN, RED = (244, 247, 252), (186, 196, 212), (84, 214, 160), (255, 128, 116)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype("/System/Library/Fonts/SFNS.ttf", size)
    f.set_variation_by_name("Bold" if bold else "Regular")
    return f


def rate(group: str) -> float:
    with (DATA / "controllers.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["group"] == group]
    return 100 * float(np.mean([int(r[k]) / int(r["layouts_per_condition"]) for r in rows for k in EXAM]))


def main() -> int:
    still = np.asarray(Image.open(sys.argv[1]).convert("RGB").resize((W, H), Image.LANCZOS), float)
    keep = np.clip((np.arange(W) - 470) / 330, 0, 1) ** 1.3  # dark on the left for the words, untouched on the right
    keep = 0.05 + 0.95 * keep[None, :, None]
    im = Image.fromarray((still * keep + np.array([11, 17, 28]) * (1 - keep)).astype(np.uint8))
    g = ImageDraw.Draw(im)
    g.text((X, 52), "dex-coder", INK, font(74, True))
    for i, line in enumerate(("We warned a coding agent", "about robot faults. Its robot", "programs got less robust.")):
        g.text((X, 166 + 50 * i), line, INK, font(40))
    a, b = f"{rate('normal'):.1f}%", f"{rate('warned'):.1f}%"
    g.text((X, 352), a, GREEN, font(80, True))
    x = X + g.textlength(a, font(80, True)) + 22
    g.line((x, 402, x + 52, 402), SOFT, 7)
    g.polygon(((x + 46, 384), (x + 74, 402), (x + 46, 420)), SOFT)
    g.text((x + 96, 352), b, RED, font(80, True))
    g.text((X, 456), "Average success over five test faults: standard prompt vs. warning", SOFT, font(22))
    g.text((X, 488), "20 programs each, by Claude Sonnet 5.6. A soft elbow drove the drop.", SOFT, font(22))
    g.text((X, 574), "Simulation (MuJoCo), rendered in Blender", SOFT, font(20))
    im.save(sys.argv[2], optimize=True)
    print(sys.argv[2], a, b, round(Path(sys.argv[2]).stat().st_size / 1e6, 2), "MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
