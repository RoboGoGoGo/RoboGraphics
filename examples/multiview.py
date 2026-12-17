"""Compare repeated single views with the same ordered camera set in a batched call."""

import argparse
import json
from time import perf_counter

import numpy as np
from robographics import Renderer
from robographics.demo import MODELS, demo
from robographics.viewer import orbit


def cameras(camera, count):
    return [
        orbit(camera, yaw, 0.12 * np.cos(3 * yaw), 1.1) for yaw in np.linspace(-1.1, 1.1, count)
    ]


def verify(renderer, scene, views):
    """Compare every channel at exactly the same physical state."""
    batch = renderer.render_batch(scene, views)
    for i, c in enumerate(views):
        single = renderer.render(scene, c)
        for channel, reference in zip(batch, single, strict=True):
            np.testing.assert_array_equal(channel[i], reference, err_msg=f"View {i}")
    return sum(channel.nbytes for channel in batch)


def measure(renderer, rig, motion, views, chunk, full, repeats):
    groups = [renderer.prepare_cameras(views[i : i + chunk]) for i in range(0, len(views), chunk)]
    capture = renderer.render_batch if full else renderer.rgb_batch
    elapsed = []
    stages = []
    for step in range(repeats + 3):
        t = perf_counter()
        motion.apply(rig, step % len(motion.frames))
        timings = []
        for group in groups:
            capture(rig.scene, group)
            if renderer._gpu.profile:
                timings.append(renderer._gpu.stages_ms)
        elapsed.append(perf_counter() - t)
        if timings:
            stages.append(np.sum(timings, axis=0))
    times = np.array(elapsed[3:])
    result = {
        "views_per_s": round(len(views) / times.mean(), 1),
        "median_ms": round(np.median(times) * 1000, 2),
        "p95_ms": round(np.percentile(times, 95) * 1000, 2),
    }
    if stages:
        medians = np.median(stages[3:], axis=0).round(3)
        result.update(zip(("draw_ms", "copy_map_ms", "pack_ms"), medians, strict=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=int, default=64)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--height", type=int, default=120)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--name", choices=MODELS, default="door")
    parser.add_argument("--chunk", type=int, help="Also benchmark this many views per submission")
    parser.add_argument("--profile", action="store_true", help="Fence stages for separate timings")
    args = parser.parse_args()
    r = Renderer(args.width, args.height)
    if args.views < 1 or args.steps < 1:
        parser.error("Choose positive view and step counts")
    if args.chunk is not None and not 1 <= args.chunk <= args.views:
        parser.error("Choose a chunk size between one and the number of views")
    if args.profile and args.views > r.max_batch_size:
        parser.error("Stage profiling requires a camera set that fits in one submission")
    r._gpu.profile = args.profile
    rig, motion = demo(args.name)
    views = cameras(rig.camera, args.views)
    motion.apply(rig, len(motion.frames) // 3)
    output = verify(r, rig.scene, views)
    print(
        json.dumps(
            dict(
                vars(args),
                adapter=r.adapter,
                parts=rig.scene.part_count,
                meshes=rig.scene.mesh_count,
                triangles=rig.scene.triangle_count,
                verified_views=len(views),
                output_bytes=output,
            )
        ),
        flush=True,
    )
    for full in [False, True]:
        for chunk in sorted({1, args.chunk or args.views, args.views}):
            result = measure(r, rig, motion, views, chunk, full, args.steps)
            print(
                json.dumps(dict(result, chunk=chunk, channels="all" if full else "rgb")), flush=True
            )


if __name__ == "__main__":
    main()
