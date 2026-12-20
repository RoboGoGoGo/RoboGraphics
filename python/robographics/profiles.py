"""Calibrated policy observations and clean, supersampled presentation views."""

import numpy as np

from .core import Renderer
from .sensors import SensorRenderer, calibrated_camera


def resolution(size):
    if (
        not isinstance(size, (list, tuple))
        or len(size) != 2
        or any(type(d) is not int or not 1 <= d <= 4096 for d in size)
    ):
        raise ValueError("Expected [width, height] within 1..4096")
    return tuple(size)


def resized(calibration, size):
    """Keep vertical FOV, pixel aspect, optical pose and off-axis shift in view units."""
    width, height = resolution(size)
    scale = height / calibration["height"]
    k = np.array(calibration["K"], float)
    k[:2] *= scale
    # Pixel centers are integers. Center the wider/narrower horizontal window.
    k[:2, 2] += (scale - 1) / 2
    k[0, 2] += (width - calibration["width"] * scale) / 2
    return dict(calibration, width=width, height=height, K=k.tolist())


def policy_renderer():
    """Batched RGB, metric depth and labels without studio shadow passes."""
    return SensorRenderer(quality="training")


class DemoRenderer:
    """RGB-only studio lighting with spatial AA at a single simulation instant."""

    def __init__(self, size=(1920, 1080), samples=2):
        self.size = resolution(size)
        if type(samples) is not int or samples not in (1, 2, 4):
            raise ValueError("Choose 1, 2 or 4 samples per pixel")
        self.offsets = {
            1: [(0, 0)],
            2: [(-0.25, -0.25), (0.25, 0.25)],
            4: [(x, y) for x in (-0.25, 0.25) for y in (-0.25, 0.25)],
        }[samples]
        self.renderer = Renderer(*self.size, quality="studio", shadow_size=2048)

    def render(self, worlds, transforms, calibration):
        """Use one recorded WorldBatch pose. Bound memory even for 4K views."""
        cal = resized(calibration, self.size)
        cx, cy = cal["K"][0][2], cal["K"][1][2]
        total = None
        for dx, dy in self.offsets:
            cal["K"][0][2], cal["K"][1][2] = cx + dx, cy + dy
            rgb = self.renderer.render_worlds(
                worlds, calibrated_camera(cal), transforms=transforms, rgb_only=True
            )[0]
            if len(self.offsets) == 1:
                return rgb.copy()
            if total is None:
                total = rgb.astype(np.uint16)
            else:
                total += rgb
        n = len(self.offsets)
        total += n // 2
        total //= n
        return total.astype(np.uint8)
