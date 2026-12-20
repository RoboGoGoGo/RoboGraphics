"""Replay matched RoboPhysics recordings side by side, in simulation time."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path
from zipfile import ZipFile

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from robographics.collection import intervals


def compare(point, patch, output, lane=1):
    if output.exists():
        raise FileExistsError(output)

    def meta(path):
        with ZipFile(path) as z:
            return json.loads(z.read("manifest.json"))

    a, b = meta(point), meta(patch)
    if a["physics"]["dynamics"] != b["physics"]["dynamics"] or any(
        a[k] != b[k] for k in ("dt_s", "camera", "weak_first", "cycles", "retries")
    ):
        raise ValueError("Expected matched models and camera calibration")
    if not 0 <= lane < len(a["lengths"]):
        raise ValueError("Unknown lane")

    def sample(path):
        for row in intervals(path):
            if row["lane"] == lane:
                yield row

    def title(m):
        r = m["physics"]["config"]["kwargs"]["scene"]["model"]["team"]["pad_compliance"][
            "patch_radius"
        ]
        return f"Pad radius   {1000 * r:g} mm" if r else "Point contact"

    titles = [title(a), title(b)]
    encode = imageio_ffmpeg.write_frames(
        str(output), (960, 544), fps=1.0 / a["dt_s"], quality=8, codec="libx264", macro_block_size=1
    )
    encode.send(None)
    small = ImageFont.load_default(size=17)
    large = ImageFont.load_default(size=23)
    panels = [None, None]
    placements = [0, 0]
    try:
        for tick, rows in enumerate(zip_longest(sample(point), sample(patch))):
            canvas = Image.new("RGB", (960, 544), "#101820")
            draw = ImageDraw.Draw(canvas)
            draw.text((20, 14), "RoboPhysics   /   Cooperative lift", fill="#f5f7fa", font=large)
            draw.text(
                (938, 18),
                f"Lane {lane}     {(tick + 1) * a['dt_s']:.2f} s",
                anchor="ra",
                fill="#afc4d2",
                font=small,
            )
            for j, row in enumerate(rows):
                if row is not None:
                    panel = Image.new("RGB", (448, 464), "#1c2a36")
                    d = ImageDraw.Draw(panel)
                    rgb = Image.fromarray(row["next_observation"]["rgb"])
                    rgb.thumbnail((448, 336))
                    panel.paste(rgb, ((448 - rgb.width) // 2, 44 + (336 - rgb.height) // 2))
                    d.text((12, 11), titles[j], font=small, fill="#f7f9ff")
                    phase = row["phase"].upper()
                    if row["terminal"]:
                        phase = "FAILED" if row["labels"]["failed"] else "COMPLETE"
                    col = "#ffad74" if phase in ("FAILED", "RECOVER") else "#72e4c4"
                    d.text((436, 11), phase, anchor="ra", font=small, fill=col)
                    placements[j] += int(row["labels"]["placed"])
                    z = row["next_ground_truth"]["position_m"][2]
                    d.text(
                        (12, 393), f"Crate height   {z * 1000:.0f} mm", font=small, fill="#f7f9ff"
                    )
                    d.text(
                        (436, 393),
                        f"Placed   {placements[j]} / {a['cycles']}",
                        font=small,
                        anchor="ra",
                        fill="#f7f9ff",
                    )
                    for k, f in enumerate(row["force_N"]):
                        x = 12 + k * 220
                        d.text(
                            (x, 427), f"{'LR'[k]}   {abs(f[0]):.1f} N", font=small, fill="#b6cddc"
                        )
                        d.rectangle((x + 84, 432, x + 192, 439), fill="#364a5c")
                        d.rectangle(
                            (x + 84, 432, x + 84 + min(108, abs(f[0]) * 10.8), 439), fill="#72e4c4"
                        )
                    panels[j] = panel
                canvas.paste(panels[j], (20 + 472 * j, 60))
            encode.send(canvas.tobytes())
        for _ in range(round(0.8 / a["dt_s"])):
            encode.send(canvas.tobytes())
    finally:
        encode.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("point", "patch", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--lane", type=int, default=1)
    compare(**vars(p.parse_args()))
