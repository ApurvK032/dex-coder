"""Turn a finished video into an animated WebP. GitHub plays that on the file's own page; it does not play mp4 files from a repository.

    make_webp.py docs/media/two_faults_p29_realistic.mp4 docs/media/two_faults_p29_realistic.webp
"""

import sys
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image

WIDTH, FPS, QUALITY = 960, 10, 70


def main() -> int:
    source, out = sys.argv[1], Path(sys.argv[2])
    reader = imageio.get_reader(source)
    meta = reader.get_meta_data()
    step = round(meta["fps"] / FPS)
    pictures = []
    for i, frame in enumerate(reader):
        if i % step == 0:
            im = Image.fromarray(frame)
            pictures.append(im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS))
    ms = round(1000 * step / meta["fps"])
    pictures[0].save(out, save_all=True, append_images=pictures[1:], duration=ms, loop=0, quality=QUALITY, method=4)
    print(out, pictures[0].size, len(pictures), "pictures,", len(pictures) * ms / 1000, "s of", meta["duration"], "s,", round(out.stat().st_size / 1e6, 1), "MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
