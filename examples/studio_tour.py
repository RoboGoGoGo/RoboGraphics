"""Render a short tour from the same trajectories, surfaces and cameras served by Studio."""

from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from robographics import Renderer
from robographics.studio import Studio, display
from robographics.studio_capture import flow_color
from robographics.viewer import orbit

OUT = Path(__file__).resolve().parents[1] / "docs"
W, H = 1280, 800
FPS = 25


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def tour():
    big = Renderer(2 * W, 2 * H, shadow_size=2048)
    tile = Renderer(W, H, shadow_size=2048)
    studio = Studio()
    title, caption = font(25), font(17)
    encoder = imageio_ffmpeg.write_frames(
        str(OUT / "studio-tour.mp4"),
        (W, H),
        fps=FPS,
        codec="libx264",
        quality=None,
        output_params=["-threads", "4", "-crf", "18", "-movflags", "+faststart"],
    )
    encoder.send(None)

    def frame(images, text, detail, t, n, names=()):
        panel = Image.new("RGB", (W, H), (14, 21, 26))
        draw = ImageDraw.Draw(panel)
        w, h = (W, H) if len(images) == 1 else (W // 2, H // 2)
        for j, rgb in enumerate(images):
            x, y = j % 2 * w, j // 2 * h
            panel.paste(Image.fromarray(rgb).resize((w, h), Image.Resampling.LANCZOS), (x, y))
            if names:
                draw.rounded_rectangle(
                    [x + 16, y + 16, x + 42 + draw.textlength(names[j], font=caption), y + 51],
                    8,
                    fill=(19, 28, 32),
                )
                draw.text((x + 28, y + 22), names[j], font=caption, fill=(116, 231, 198))
        draw.rectangle((0, H - 65, W, H), fill=(16, 24, 28))
        draw.text((24, H - 49), text, font=title, fill="white")
        draw.text((W - 25, H - 34), detail, font=caption, fill=(175, 204, 211), anchor="rm")
        draw.rectangle((0, H - 4, W * (t + 1) / n, H), fill=(101, 226, 191))
        encoder.send(panel.tobytes())

    try:
        for key, n, text, detail in [
            (
                "warehouse",
                134,
                "Warehouse transfer",
                "SCARA    /    3 N per jaw    /    120 mm lift",
            ),
            ("kitchen", 87, "Kitchen pickup", "Suction cup    /    slow motion"),
            ("warehouse", 134, "Synchronized cameras", "Fixed views + wrist camera"),
            (
                "cascade",
                68,
                "Flow over two rocks",
                "Reconstructed water surface    /    slow motion",
            ),
            ("beam", 68, "Deformable surfaces", "Bending under load    /    slow motion"),
        ]:
            multi = text == "Synchronized cameras"
            plan = studio.plan({"scene": key}, multi=multi)
            motion = plan.motion
            for j in range(n):
                t = j / (n - 1)
                poses = motion.sample(plan.rig, t * ((len(motion.frames) - 1) / motion.hz))
                views = plan.poses(poses)
                if multi:
                    rgb = tile.rgb_batch(plan.scene, views)
                else:
                    cam = orbit(
                        views[0],
                        0.44 * (t - 0.5),
                        0.11 * np.sin(t * np.pi),
                        1 - 0.08 * np.sin(t * np.pi),
                    )
                    rgb = [big.rgb(plan.scene, cam)]
                frame(
                    rgb, text, detail, j, n, [name.title() for name in plan.views] if multi else ()
                )
        plan = studio.plan({"scene": "kitchen"})
        for i in range(len(plan.motion.frames) - 1):
            frames, cams, _, flows = plan.capture(tile, flow=True)
            panels = [display(frames[0], name, cams[0]) for name in ("rgb", "depth", "instance")]
            panels.append(flow_color(flows[0]))
            for j in range(4):
                frame(
                    panels,
                    "Sensor channels",
                    "Motion in pixels to the next recording",
                    4 * i + j,
                    4 * (len(plan.motion.frames) - 1),
                    ["RGB", "Axial depth", "Instances", "Forward flow"],
                )
            plan.index += 1
        plans = [studio.plan({"scene": key}, multi=True) for key in ("warehouse", "weak")]
        for j in range(134):
            images = []
            for plan in plans:
                poses = plan.motion.sample(plan.rig, 5.3 * j / 133)
                cams = plan.poses(poses)
                images.extend(tile.rgb_batch(plan.scene, [cams[1], cams[3]]))
            frame(
                images,
                "Matched trials",
                "Same reset, different grip limit",
                j,
                134,
                [
                    "3 N    /    Successful lift",
                    "Wrist camera",
                    "0.05 N    /    Missed grasp",
                    "Wrist camera",
                ],
            )
    finally:
        encoder.close()


if __name__ == "__main__":
    tour()
