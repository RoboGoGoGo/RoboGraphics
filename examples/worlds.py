"""Time independently moving objects on a common stage, including pose upload."""

import argparse
from time import perf_counter

import numpy as np
import robographics as rg
from robographics.demo import demo


def build(count):
    ball = rg.sphere(0.04, 32)
    pad = rg.box((0.6, 0.4, 0.02), 0.005)
    light = rg.Light(radius=0.42)
    scenes = []
    for i in range(count):
        scene = rg.Scene(light)
        color = (190, 64 + i % 160, 48) if i % 2 else (28, 110, 150 + i % 100)
        scene.add(ball, rg.Material(color, 0.32, 0.23), rg.pose((0, 0, 0.04)), instance=1)
        scene.add(pad, rg.Material((78, 91, 105)), rg.pose((0, 0, -0.01)), instance=2)
        scenes.append(scene)
    return scenes, rg.Camera((0, -0.42, 0.34), (0, 0, 0.04), fovy=37)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", type=int, default=256)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--quality", choices=["training", "studio"], default="training")
    p.add_argument("--chunk", type=int, help="Stream at most this many images per transfer")
    p.add_argument("--all", action="store_true", help="Include depth, IDs and normals")
    p.add_argument("--cuda", action="store_true", help="Return PyTorch CUDA tensors")
    p.add_argument("--scene", choices=("ball", "workbench"), default="ball")
    args = p.parse_args()
    if min(args.steps, args.worlds) < 1:
        p.error("World and step counts must be positive")
    renderer = rg.Renderer(
        args.width,
        args.height,
        quality=args.quality,
        shadow_size=256,
        device="cuda" if args.cuda else "auto",
    )
    if args.cuda:
        import torch
    capture = renderer.render_tensor if args.cuda else renderer.render_worlds
    if args.scene == "workbench":
        rig, motion = demo("workbench")
        template = renderer.prepare_worlds([rig.scene])
        poses_by_step = []
        for i in range(len(motion.frames)):
            motion.apply(rig, i)
            poses_by_step.append(template.transforms())
        poses_by_step = np.stack(poses_by_step)
        scenes, camera = [rig.scene] * args.worlds, rig.camera
    else:
        scenes, camera = build(args.worlds)
    bank = renderer.prepare_cameras([camera])
    worlds = renderer.prepare_worlds(scenes)
    poses = worlds.transforms()
    phase = np.arange(args.worlds) * 2 * np.pi / args.worlds
    offsets = np.arange(args.worlds)
    durations = []
    for step in range(args.steps + 3):
        t = perf_counter()
        if args.scene == "workbench":
            poses = poses_by_step[(offsets + step) % len(poses_by_step)].reshape(-1, 4, 4)
        else:
            poses[::2, 0, 3] = 0.14 * np.sin(phase + step * 0.1)
        if args.chunk:
            for _start, images in renderer.iter_worlds(
                worlds,
                bank,
                transforms=poses,
                rgb_only=not args.all,
                tensor=args.cuda,
                chunk_size=args.chunk,
            ):
                del images
        else:
            capture(worlds, bank, transforms=poses, rgb_only=not args.all)
        if args.cuda:
            torch.cuda.current_stream().synchronize()
        durations.append(perf_counter() - t)
    timed = np.array(durations[3:])
    print(renderer.adapter, vars(args))
    print(
        f"{len(worlds) / timed.mean():.1f} worlds/s, "
        f"median {np.median(timed) * 1000:.2f} ms, p95 {np.percentile(timed, 95) * 1000:.2f} ms"
    )


if __name__ == "__main__":
    main()
