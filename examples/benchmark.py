"""Wall-clock camera latency including pose updates, GPU execution and host readback."""

import argparse
from time import perf_counter

import numpy as np
from robographics import Renderer
from robographics.demo import MODELS, demo


def measure(name, width, height, n, profile):
    rig, motion = demo(name)
    r = Renderer(width, height)
    r._gpu.profile = profile
    print(name, r.adapter, f"{width}x{height}", n, "timed frames per mode")
    for label, capture in [("RGB", r.rgb), ("All channels", r.render)]:
        elapsed = []
        stages = []
        for i in range(n + 10):
            t = perf_counter()
            motion.apply(rig, i % len(motion.frames))
            capture(rig.scene, rig.camera)
            elapsed.append(perf_counter() - t)
            if profile:
                stages.append(r._gpu.stages_ms)
        times = np.array(elapsed[10:])
        print(
            label,
            f"median {np.median(times) * 1000:.2f} ms, p95 {np.percentile(times, 95) * 1000:.2f} ms, "
            f"{1 / times.mean():.1f} frames/s",
        )

        if profile:
            print(
                "Fenced medians in ms for draw, copy and map, host packing",
                np.median(stages[10:], axis=0).round(3),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=MODELS, nargs="?", default="door")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--frames", type=int, default=100)
    p.add_argument(
        "--profile",
        action="store_true",
        help="Insert a GPU fence before readback and report stages separately",
    )
    args = p.parse_args()
    if args.frames < 1:
        p.error("Choose at least one timed frame")
    measure(args.name, args.width, args.height, args.frames, args.profile)
