"""Orbit a built-in demo, render a PNG or export aligned camera data."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .core import Renderer
from .demo import MODELS, demo


def main():
    if sys.argv[1:2] == ["studio"]:
        from .studio import main as studio

        return studio(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", choices=MODELS, default="door")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=600)
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run installed RoboPhysics instead of loading the bundled trajectory",
    )
    parser.add_argument("--actions", type=Path, help="Simulate a RoboPhysics JSON control sequence")
    parser.add_argument(
        "--output", type=Path, help="Save a new .png or .npz instead of opening a window"
    )
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()
    try:
        actions = json.loads(args.actions.read_text()) if args.actions else None
        rig, motion = demo(args.name, simulate=args.simulate, actions=actions)
        if args.output is None:
            from .viewer import view

            view(rig, motion, width=args.width, height=args.height)
            return
        if args.output.suffix not in (".npz", ".png"):
            parser.error("Choose .png or .npz")
        if not 0 <= args.frame < len(motion.frames):
            parser.error(f"Use a frame from 0 to {len(motion.frames) - 1}")
        motion.apply(rig, args.frame)
        renderer = Renderer(args.width, args.height)
        if args.output.suffix == ".npz":
            frame = renderer.render(rig.scene, rig.camera)
            with args.output.open("xb") as output:
                np.savez_compressed(output, **frame._asdict())
        else:
            from PIL import Image

            image = Image.fromarray(renderer.rgb(rig.scene, rig.camera))
            with args.output.open("xb") as output:
                image.save(output, format="PNG")
        print(renderer.adapter, args.output)
    except (ValueError, RuntimeError, ImportError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
