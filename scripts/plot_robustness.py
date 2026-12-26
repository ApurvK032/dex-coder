"""Generate self-contained SVG charts from the paired trials. No plotting packages."""

import argparse
from xml.etree import ElementTree as ET

from robustness import DEMO, LAYOUT, ROOT, SEEDS, changes, load_data, rates

MEDIA = ROOT / "docs" / "media"
INK, MUTED, GRID, PAPER = "#11263c", "#536980", "#cbd8e2", "#f5f8fa"
NAVY, TEAL, ORANGE = "#315174", "#08796d", "#bb4e1e"
MINT, CORAL, WHITE, PALE = "#53e0bb", "#ff9977", "#f8fbff", "#bfd0df"


def svg(width, height, title, description, background=PAPER):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width=str(width),
                      height=str(height), viewBox=f"0 0 {width} {height}",
                      role="img", **{"aria-labelledby": "title desc",
                                     "font-family": "Arial, Helvetica, sans-serif"})
    ET.SubElement(root, "title", id="title").text = title
    ET.SubElement(root, "desc", id="desc").text = description
    rect(root, 0, 0, width, height, background)
    return root


def rect(root, x, y, width, height, fill):
    return ET.SubElement(root, "rect", x=f"{x:g}", y=f"{y:g}",
                         width=f"{width:g}", height=f"{height:g}", fill=fill)


def label(root, x, y, value, size=20, color=INK, bold=False, anchor="start"):
    attrs = {"text-anchor": anchor, "font-size": str(size),
             "font-weight": "700" if bold else "400"}
    ET.SubElement(root, "text", x=f"{x:g}", y=f"{y:g}", fill=color, **attrs).text = str(value)


def mark(root, x, y, passed, radius=3.7):
    if passed:
        ET.SubElement(root, "circle", cx=str(x), cy=str(y), r=str(radius), fill=MINT)
    else:
        d = radius * 0.8
        path = f"M{x-d:g} {y-d:g}l{2*d:g} {2*d:g}m{-2*d:g} 0l{2*d:g} {-2*d:g}"
        ET.SubElement(root, "path", d=path, stroke=CORAL,
                      **{"stroke-width": "2", "stroke-linecap": "round"})


def example(layouts):
    """All six outcomes per layout. The highlighted column is the demo seed."""
    root = svg(1200, 444, f"{DEMO} on 50 cube-sorting layouts",
               f"Each column is one layout. The outline marks layout {LAYOUT}. "
               "Circles indicate success and crosses indicate failure.", INK)
    label(root, 34, 49, f"{DEMO}   /   Cube sorting", 30, WHITE, True)
    for x, result in [(932, True), (1072, False)]:
        mark(root, x, 40, result, 6)
        label(root, x + 16, 47, "Success" if result else "Failure", 21, WHITE)
    rect(root, 34, 74, 1132, 1, "#41566b")
    for x, title in [(34, "Robot condition"), (260, "Correction"),
                     (405, f"Layout {LAYOUT}"), (588, "All 50 layouts in seed order")]:
        label(root, x, 112, title, 19, PALE, True)
    label(root, 1166, 112, "Success", 19, PALE, True, "end")

    first, step = 593, 9.6
    outline_x = first + SEEDS.index(LAYOUT) * step - 7
    rect(root, outline_x, 130, 14, 290, "#284862").attrib.update(
        {"stroke": PALE, "stroke-width": "1.5", "rx": "4"})
    for i, (key, title) in enumerate([("soft", "Soft elbow"), ("shoulder", "Shoulder error"),
                                      ("healthy", "Healthy robot")]):
        y = 155 + i * 100
        if i:
            rect(root, 34, y - 30, 1132, 1, "#334a61")
        label(root, 34, y + 27, title, 24, WHITE, True)
        for j, state in enumerate(("on", "off")):
            cy = y + 40 * j
            field = f"{key}_{state}"
            passed = layouts[LAYOUT][field]
            label(root, 260, cy + 8, state.title(), 23, WHITE)
            label(root, 405, cy + 8, "Success" if passed else "Failure", 23,
                  MINT if passed else CORAL, True)
            for index, seed in enumerate(SEEDS):
                mark(root, round(first + index * step, 1), cy, layouts[seed][field])
            percent = rates(layouts.values(), key)[j]
            label(root, 1166, cy + 8, f"{percent:.0f}%", 24, WHITE, True, "end")
    return root


def correction(rows):
    root = svg(1100, 462, "Task success with and without sensor correction",
               "34 controllers on 50 layouts per condition. Change is the off rate "
               "minus the on rate, in percentage points, calculated before rounding.")
    label(root, 34, 53, "Task success", 34, bold=True)
    for x, color, name in [(475, NAVY, "Correction on"), (740, TEAL, "Correction off")]:
        rect(root, x, 33, 17, 17, color)
        label(root, x + 28, 51, name, 23)
    rect(root, 34, 82, 1032, 1, GRID)
    start, width = 290, 510
    for tick in range(0, 101, 25):
        x = start + width * tick / 100
        label(root, x, 125, f"{tick}%", 19, MUTED, anchor="middle")
        rect(root, x, 140, 1, 290, GRID)
    label(root, 1066, 125, "Change", 20, MUTED, True, "end")
    for index, (key, name, detail) in enumerate([
        ("soft", "Soft elbow", "8% stiffness"), ("shoulder", "Shoulder sensor", "8° error"),
        ("healthy", "Healthy robot", "No injected fault")
    ]):
        y = 156 + index * 101
        label(root, 34, y + 22, name, 25, bold=True)
        label(root, 34, y + 52, detail, 21, MUTED)
        on, off, delta = rates(rows, key)
        for dy, value, color in [(0, on, NAVY), (34, off, TEAL)]:
            length = width * value / 100
            rect(root, start, y + dy, length, 22, color)
            label(root, start + length + 11, y + dy + 20, f"{value:.1f}%", 23, color, True)
        color = MUTED if key == "healthy" else (TEAL if delta > 0 else ORANGE)
        label(root, 1066, y + 37, f"{delta:+.1f} pp".replace("-", "−"), 25, color, True, "end")
    return root


def tradeoffs(paired):
    deltas = changes(paired)
    ids = sorted(deltas, key=lambda c: (-deltas[c][0], deltas[c][1], c))
    root = svg(1360, 670, "Change in success after disabling the correction",
               "Two bars per controller in percentage points, off minus on. "
               "Zero means there was no change. Ordered by soft elbow improvement.")
    label(root, 40, 60, "Change in success after disabling the correction", 36, bold=True)
    label(root, 40, 105, "Each pair is one controller. Values are percentage points.", 24, MUTED)
    for x, color, name in [(40, TEAL, "Soft elbow"), (275, ORANGE, "Shoulder sensor error")]:
        rect(root, x, 139, 20, 20, color)
        label(root, x + 30, 158, name, 25)
    left, pitch, zero, scale = 96, 36, 422, 2.2
    for tick in range(-80, 101, 20):
        y = zero - tick * scale
        rect(root, left, y, len(ids) * pitch, 1, GRID)
        text = f"{tick:+d}".replace("-", "−") if tick else "0"
        label(root, 82, y + 7, text, 19, MUTED, anchor="end")
    label(root, 82, 637, "ID", 19, MUTED, True, "end")
    for index, cid in enumerate(ids):
        center = left + pitch * (index + 0.5)
        label(root, center, 637, cid[1:], 19, INK, cid == DEMO, "middle")
        # Separate tracks even when both changes have the same sign (e.g. p38).
        for dx, value, color in zip((-14, 1), deltas[cid], (TEAL, ORANGE)):
            if value:
                bar = rect(root, center + dx, zero - scale * max(value, 0), 13,
                           abs(value) * scale, color)
                ET.SubElement(bar, "title").text = f"{cid} {value:+.0f} pp"
    rect(root, left, zero, len(ids) * pitch, 1.5, "#758799")
    return root


def figures(paired):
    rows = [r for layouts in paired.values() for r in layouts.values()]
    return {f"{DEMO}.svg": example(paired[DEMO]), "correction.svg": correction(rows),
            "controller-tradeoffs.svg": tradeoffs(paired)}


def render(root):
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8") + b"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check saved charts without writing.")
    args = parser.parse_args()
    _, paired = load_data()
    if not args.check:
        MEDIA.mkdir(parents=True, exist_ok=True)
    for name, root in figures(paired).items():
        path = MEDIA / name
        data = render(root)
        if args.check:
            if not path.exists() or path.read_bytes() != data:
                raise SystemExit(f"Missing or stale: {name}. Run {Path(__file__).name} to rebuild.")
        else:
            path.write_bytes(data)
        print(("Verified " if args.check else "Wrote ") + name)


if __name__ == "__main__":
    main()
