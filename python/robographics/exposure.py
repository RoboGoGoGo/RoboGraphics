"""Time-sampled RGB exposure and synchronous geometry for robot cameras."""

from dataclasses import dataclass

import numpy as np

from .core import Frame


@dataclass(frozen=True)
class Shutter:
    """A timestamp marks the last row's exposure end. All samples use present or past states."""

    exposure_s: float = 0.0
    samples: int = 1
    readout_s: float = 0.0
    bands: int = 1

    def __post_init__(self):
        if (
            any(type(x) is not int or x < 1 for x in (self.samples, self.bands))
            or not 0 <= self.exposure_s < np.inf
            or not 0 <= self.readout_s < np.inf
            or (self.samples > 1) != (self.exposure_s > 0)
            or (self.bands > 1) != (self.readout_s > 0)
        ):
            raise ValueError("Pair exposure with multiple samples and readout with multiple bands")

    def times(self, seconds, height):
        """Yield top-inclusive, bottom-exclusive row spans and their exposure endpoints."""
        if self.bands > height or not 0 <= seconds < np.inf:
            raise ValueError("Invalid readout time or band count")
        for i in range(self.bands):
            lag = self.readout_s * (self.bands - i - 1) / max(1, self.bands - 1)
            yield i * height // self.bands, (i + 1) * height // self.bands, max(0.0, seconds - lag)

    def render(self, renderer, scene, cameras, seconds, set_time, *, photo=None):
        """Render simultaneous views. set_time(s) must place the scene at absolute time s.

        For moving cameras pass a callback cameras(s) returning the views at s.
        Depth, IDs and normals come from the last sample of each band.
        """
        if photo is not None:
            from .photography import photograph

            if not callable(cameras):
                cameras = tuple(cameras)
        elif not callable(cameras):
            cameras = renderer.prepare_cameras(cameras)
        output = None
        try:
            for lo, hi, end in self.times(seconds, renderer.height):
                rows = slice(lo, hi)
                rgb_sum = 0.0
                for j in range(self.samples):
                    t = max(
                        0.0,
                        end - self.exposure_s * (self.samples - j - 1) / max(1, self.samples - 1),
                    )
                    set_time(t)
                    views = cameras(t) if callable(cameras) else cameras
                    if photo is not None:
                        rgb = photograph(
                            scene, views, width=renderer.width, height=renderer.height, **photo
                        )
                    if j + 1 == self.samples:
                        frame = renderer.render_batch(scene, views)
                        if photo is not None:
                            frame = frame._replace(rgb=rgb)
                        if self.samples == self.bands == 1:
                            return frame
                        rgb = frame.rgb
                    elif photo is None:
                        rgb = renderer.rgb_batch(scene, views)
                    rgb_sum += (rgb[:, rows].astype(np.float32) / 255.0) ** 2.2
                if output is None:
                    output = Frame(*(np.empty_like(v) for v in frame))
                output.rgb[:, rows] = np.rint(255 * (rgb_sum / self.samples) ** (1 / 2.2)).clip(
                    0, 255
                )
                for dest, src in zip(output[1:], frame[1:], strict=True):
                    dest[:, rows] = src[:, rows]
        finally:
            # Restore the requested time even if an intermediate exposure failed.
            if self.bands > 1 or self.samples > 1:
                set_time(seconds)
        return output
