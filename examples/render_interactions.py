"""Render the offline shared lift and stair recordings at their recorded poses."""

from pathlib import Path

import imageio_ffmpeg
from robographics import Renderer
from robographics.gallery import featured


def render(key, fps):
    rig, motion, _ = featured(key)
    camera = Renderer(1280, 800, shadow_size=2048)
    output = Path(__file__).resolve().parents[1] / "docs" / (key + ".mp4")
    writer = imageio_ffmpeg.write_frames(
        str(output),
        (1280, 800),
        fps=fps,
        codec="libx264",
        quality=None,
        output_params=["-threads", "4", "-crf", "17", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for i in range(len(motion.frames)):
            motion.apply(rig, i)
            rgb = camera.rgb(rig.scene, rig.camera)
            writer.send(rgb.tobytes())
        for _ in range(fps // 2):
            writer.send(rgb.tobytes())
    finally:
        writer.close()


if __name__ == "__main__":
    render("team_lift", 10)
    render("stairs", 25)
    render("team_push", 25)
