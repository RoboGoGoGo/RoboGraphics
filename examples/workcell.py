"""Compare synchronized cameras across independently posed assembly lines."""

import argparse
from time import perf_counter

import numpy as np
import robographics as rg
from robographics.demo import demo


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stations", type=int, default=9)
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--steps", type=int, default=30)
    args = p.parse_args()
    if min(vars(args).values()) < 1:
        p.error("Positive counts required")
    rig, motion = demo("workbench")
    scene = rg.Scene(rig.scene.light)
    for j in range(args.stations):
        scene.place(rig.scene, rg.pose(((j - args.stations // 2) * 1.55, 0, 0)), id_offset=100 * j)
    print(f"{scene.part_count} parts, {scene.triangle_count} triangles per world")
    group = rg.WorldBatch([scene] * args.worlds)
    # Record which rows move at the central station in one world.
    template = rg.WorldBatch([rig.scene])
    poses = []
    for i in range(len(motion.frames)):
        motion.apply(rig, i)
        poses.append(template.transforms())
    poses = np.stack(poses)
    active = np.where((poses != poses[0]).any(axis=(0, 2, 3)))[0]
    station_id = 100 * (args.stations // 2)
    rows = group.placement_indices(world=0, instances=np.arange(station_id + 1, station_id + 101))[
        active
    ]
    offsets = np.arange(args.worlds)
    rows = rows[None, :] + scene.part_count * offsets[:, None]
    poses = poses[:, active]
    baseline = {}
    for cull, packed in [(False, False), (True, False), (True, True)]:
        r = rg.Renderer(320, 240, quality="training", culling=cull)
        cams = r.prepare_cameras([rig.camera])
        transforms = group.pose_buffer() if packed else group.transforms()
        times = []
        for step in range(args.steps + 3):
            start = perf_counter()
            transforms[rows] = poses[(step + offsets) % len(poses)]
            frame = r.render_worlds(group, cams, transforms=transforms)
            times.append(perf_counter() - start)
            if step in (0, args.steps + 2):
                if step not in baseline:
                    baseline[step] = frame
                else:
                    for a, b in zip(baseline[step], frame, strict=True):
                        np.testing.assert_array_equal(a, b)
        ms = np.array(times[3:]) * 1000
        print(
            r.adapter,
            f"{cull=} {packed=} median {np.median(ms):.2f} ms, p95 {np.percentile(ms, 95):.2f} ms",
        )


if __name__ == "__main__":
    main()
