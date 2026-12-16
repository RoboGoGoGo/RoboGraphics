"""Make a synchronized four-camera clip from the bundled gripper trajectory."""

from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from robographics import Camera, Renderer
from robographics.demo import demo


def capture():
    rig, motion = demo("workbench")
    cameras = [
        rig.camera,
        Camera((0, 0, 0.42), (0, 0, 0), up=(0, 1, 0), fovy=28),
        Camera((-0.193, -0.24, 0.118), (0, 0, 0.026), fovy=24),
        Camera((0.014, -0.24, 0.052), (0, 0, 0.03), fovy=19),
    ]
    renderer = Renderer(1440, 900, shadow_size=2048)
    bank = renderer.prepare_cameras(cameras)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    except OSError:
        font = ImageFont.load_default(size=17)
    # Show the approach and initial hold. The rest of the recording is stationary.
    for index in range(20):
        motion.apply(rig, index)
        views = renderer.rgb_batch(rig.scene, bank)
        panel = Image.new("RGB", (1440, 900), (15, 30, 38))
        draw = ImageDraw.Draw(panel)
        for i, title in enumerate(("01   STATION", "02   OVERHEAD", "03   GUIDE", "04   JAWS")):
            x, y = i % 2 * 720, i // 2 * 450
            tile = Image.fromarray(views[i]).resize((716, 446), Image.Resampling.LANCZOS)
            panel.paste(tile, (x + 2, y + 2))
            draw.rectangle(
                (x + 16, y + 16, x + 42 + draw.textlength(title, font), y + 49), fill=(15, 30, 38)
            )
            draw.rectangle((x + 16, y + 16, x + 20, y + 49), fill=(253, 153, 49))
            draw.text((x + 31, y + 32), title, fill="white", font=font, anchor="lm")
        yield panel


def write_video():
    root = Path(__file__).resolve().parents[1] / "docs"
    root.mkdir(exist_ok=True)
    encoder = imageio_ffmpeg.write_frames(
        str(root / "workbench.mp4"),
        (1440, 900),
        fps=25,
        codec="libx264",
        macro_block_size=2,
        quality=None,
        output_params=["-threads", "4", "-crf", "17", "-movflags", "+faststart"],
    )
    encoder.send(None)
    previews = []
    try:
        for panel in capture():
            # Two display frames per recorded sample for half-speed playback.
            pixels = panel.tobytes()
            encoder.send(pixels)
            encoder.send(pixels)
            previews.append(panel.resize((960, 600), Image.Resampling.LANCZOS))
    finally:
        encoder.close()
    previews[0].save(
        root / "workbench.webp",
        save_all=True,
        append_images=previews[1:],
        duration=80,
        loop=0,
        quality=88,
        method=4,
    )


if __name__ == "__main__":
    write_video()
