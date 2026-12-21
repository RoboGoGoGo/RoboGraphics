"""Render matched Studio views for the guide using an installed GPU and optional Cycles."""

import argparse
from pathlib import Path

from PIL import Image
from robographics import laboratory
from robographics.photography import photograph
from robographics.studio import Studio, display


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--photos", action="store_true")
    parser.add_argument(
        "--archive", type=Path, default=root.parent / "robophysics/docs/replays.zip"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    studio = Studio(args.archive)
    steps = laboratory.catalog()
    for geometry in ("detailed", "collision"):
        params = {
            "scene": "physics-gripper",
            "geometry": geometry,
            "frame": steps["gripper"]["step"],
        }
        plan = studio.plan(params)
        if not plan.rig.fitted:
            raise ValueError("Expected the RoboPhysics laboratory recording")
        frames, cameras, *_ = plan.capture(studio.renderer("large"))
        ball = plan.rig.labels["payload.body"]
        visible = (frames[0].instance == ball).sum()
        print(f"{geometry} gripper, visible ball pixels {visible}")
        channels = ("rgb", "depth", "instance", "normal") if geometry == "detailed" else ("rgb",)
        for channel in channels:
            rgb = display(frames[0], channel, cameras[0])
            Image.fromarray(rgb).save(args.out / f"gripper-{geometry}-{channel}.png")
    if args.photos:
        for name in (
            "gripper",
            "motor",
            "relay",
            "team_lift",
            "hammock",
            "servo",
            "sieve",
            "pinch",
            "stir",
        ):
            rig, motion, _ = studio.load("physics-" + name)
            if not rig.fitted:
                raise ValueError(f"Expected the RoboPhysics {name} recording")
            motion.apply(rig, steps[name]["step"])
            rgb = photograph(rig.scene, rig.camera, width=1120, height=700, samples=20, bounces=12)
            Image.fromarray(rgb[0]).save(args.out / f"{name}.png")


if __name__ == "__main__":
    main()
