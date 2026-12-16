"""Regenerate the README media. Only the presentation frames use supersampling."""

from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from robographics import Renderer
from robographics.demo import demo
from robographics.viewer import orbit

OUT = Path(__file__).resolve().parents[1] / "docs"


def clip(name):
    rig, motion = demo(name)
    camera = Renderer(2560, 1600, shadow_size=2048)
    encoder = imageio_ffmpeg.write_frames(
        str(OUT / (name + ".mp4")),
        (1280, 800),
        fps=25,
        codec="libx264",
        quality=None,
        output_params=["-threads", "4", "-crf", "17", "-movflags", "+faststart"],
    )
    encoder.send(None)
    previews = []
    try:
        for i in range(100):
            t = i / 99
            # 25 Hz sensor poses played at half speed. The orbit is independent.
            motion.apply(rig, i // 2)
            if name == "door":
                cam = orbit(
                    rig.camera, 0.43 * np.sin(np.pi * t) - 0.16, -0.09 * np.sin(np.pi * 2 * t), 1.04
                )
            else:
                cam = orbit(rig.camera, -0.78 * np.sin(np.pi * t), 0.20 * np.sin(np.pi * t), 1.0)
            rgb = camera.rgb(rig.scene, cam)
            image = Image.fromarray(rgb).resize((1280, 800), Image.Resampling.LANCZOS)
            encoder.send(image.tobytes())
            if i % 2 == 0:
                previews.append(image.resize((512, 320), Image.Resampling.LANCZOS))
    finally:
        encoder.close()
    previews[0].save(
        OUT / (name + ".webp"),
        save_all=True,
        append_images=previews[1:],
        loop=0,
        duration=[80] * 49 + [680],
        quality=86,
        method=4,
    )


def channels():
    rig, motion = demo("gripper")
    motion.apply(rig, 20)
    r = Renderer(768, 480)
    f = r.render(rig.scene, rig.camera)
    depth = np.clip((0.52 - f.depth) / 0.31, 0, 1)
    colors = np.array([[15, 23, 40], [44, 68, 135], [44, 179, 184], [255, 227, 136]])
    depth = np.stack([np.interp(depth * 3, np.arange(4), c) for c in colors.T], axis=2)
    labels = np.array([[0, 0, 0], [58, 185, 174], [229, 98, 84], [255, 179, 65], [54, 71, 93]])
    views = [f.rgb, depth, labels[f.instance], (f.normal + 1) * 127.5]
    panel = Image.new("RGB", (1536, 1056), (14, 25, 37))
    d = ImageDraw.Draw(panel)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 23)
    except OSError:
        font = ImageFont.load_default(size=23)
    for i, title in enumerate(("RGB", "Axial depth", "Instance ID", "World normal")):
        x, y = i % 2 * 768, i // 2 * 528
        panel.paste(Image.fromarray(views[i].astype(np.uint8)), (x, y + 48))
        d.text((x + 16, y + 24), title, fill=(230, 239, 248), font=font, anchor="lm")
    panel.save(OUT / "channels.jpg", quality=94, subsampling=0)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    channels()
    for name in ("door", "gripper"):
        clip(name)
