"""Measure sparse visibility with a grid of identical, independently placed meshes."""

from time import perf_counter

import numpy as np
import robographics as rg


def main():
    scene = rg.Scene()
    mesh = rg.sphere(0.085, 36).with_lod(rg.sphere(0.085, 10))
    for j in range(32):
        for i in range(32):
            scene.add(
                mesh, transform=rg.pose(((i - 16) * 0.3, j * 0.3, 0)), instance=1 + i + 32 * j
            )
    cam = rg.Camera((0, -0.5, 1.3), (0, 0.4, 0), fovy=36)
    baseline = None
    for culling, threshold in [(False, 0), (True, 0), (True, 40)]:
        r = rg.Renderer(320, 240, culling=culling, lod_pixels=threshold, quality="training")
        frame = r.render(scene, cam)
        if baseline is None:
            baseline = frame
        elif not threshold:
            for expected, got in zip(baseline, frame, strict=True):
                np.testing.assert_array_equal(expected, got)
        times = []
        for _ in range(33):
            start = perf_counter()
            r.rgb(scene, cam)
            times.append(perf_counter() - start)
        print(f"{culling=} {threshold=} median RGB {np.median(times[3:]) * 1000:.2f} ms")


if __name__ == "__main__":
    main()
