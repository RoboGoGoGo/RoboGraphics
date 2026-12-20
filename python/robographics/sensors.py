"""Bridge metric camera calibration to RGB-D rendering and optional sensor effects."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import Camera, Frame, pose
from .exposure import Shutter


def calibrated_camera(calibration):
    """Create a perspective view from a right/down/forward metric calibration."""
    t = np.asarray(calibration["camera_to_world_cv"], float)
    k = np.asarray(calibration["K"], float)
    if (
        t.shape != (4, 4)
        or not np.allclose(t, pose(t[:3, 3], t[:3, :3]), atol=1e-9, rtol=0)
        or k.shape != (3, 3)
        or not np.isfinite(k).all()
        or not np.allclose(k[2], (0, 0, 1))
        or k[0, 1] != 0
        or k[1, 0] != 0
        or any(type(calibration[a]) is not int or calibration[a] <= 0 for a in ("width", "height"))
    ):
        raise ValueError("Invalid pinhole calibration")
    eye = t[:3, 3]
    camera = Camera(
        eye,
        eye + t[:3, 2],
        up=-t[:3, 1],
        exposure=calibration.get("exposure", 1.0),
        near=calibration.get("near_clip_m", 0.005),
        far=calibration.get("far_clip_m", 100.0),
        intrinsics=(k[0, 0], k[1, 1], k[0, 2], k[1, 2]),
    )
    camera.matrix(calibration["width"], calibration["height"])
    return camera


@dataclass(frozen=True)
class SensorEffects:
    """RGB-D perturbations. Pixel remapping uses ideal_xy = observed_xy * (1+k*r²)."""

    inverse_k1: float = 0.0
    rgb_sigma: float = 0.0
    depth_sigma_m: float = 0.0
    dropout: float = 0.0
    depth_sigma_per_m2: float = 0.0
    depth_step_m: float = 0.0
    edge_dropout: float = 0.0
    vignette: float = 0.0
    shot_noise: float = 0.0
    blur_sigma_px: float = 0.0

    def __post_init__(self):
        if (
            any(type(v) not in (float, int) or not np.isfinite(v) for v in vars(self).values())
            or not 0 <= self.blur_sigma_px <= 20
            or not 0 <= self.dropout <= 1
            or not 0 <= self.edge_dropout <= 1
            or min(
                self.rgb_sigma,
                self.depth_sigma_m,
                self.depth_sigma_per_m2,
                self.depth_step_m,
                self.vignette,
                self.shot_noise,
            )
            < 0
        ):
            raise ValueError("Invalid sensor effects")

    def apply(self, frame, calibration, *, seed):
        """Apply to one view, preserving geometry IDs and normals across lens distortion."""
        cam = calibrated_camera(calibration)
        h, w = calibration["height"], calibration["width"]
        if any(a.shape[:2] != (h, w) for a in frame):
            raise ValueError("Frame dimensions differ from calibration")
        rgb, depth, ids, normal = frame
        if self.inverse_k1 or self.vignette:
            fx, fy, cx, cy = cam.intrinsics
            y, x = np.ogrid[:h, :w]
            r2 = ((x - cx) / fx) ** 2 + ((y - cy) / fy) ** 2
        if self.inverse_k1:
            radial = self.inverse_k1 * r2
            if np.min(1 + 3 * radial) <= 0:
                raise ValueError("Non-monotone radial mapping")
            u = np.rint(cx + (x - cx) * (1 + radial)).astype(int)
            v = np.rint(cy + (y - cy) * (1 + radial)).astype(int)
            bad = (u < 0) | (u >= w) | (v < 0) | (v >= h)
            arrays = [a[v.clip(0, h - 1), u.clip(0, w - 1)] for a in frame]
            for a in arrays:
                a[bad] = 0
            rgb, depth, ids, normal = arrays
        rng = np.random.default_rng(seed)
        if self.rgb_sigma or self.shot_noise or self.vignette or self.blur_sigma_px:
            signal = rgb.astype(np.float32)
            if self.blur_sigma_px:
                radius = int(np.ceil(3 * self.blur_sigma_px))
                weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / self.blur_sigma_px) ** 2)
                weights = (weights / weights.sum()).astype(np.float32)
                for axis in (0, 1):
                    padding = [(0, 0)] * 3
                    padding[axis] = (radius, radius)
                    source = np.pad(signal, padding, mode="edge").swapaxes(0, axis)
                    dest = signal.swapaxes(0, axis)
                    dest.fill(0)
                    for j, k in enumerate(weights):
                        dest += k * source[j : j + len(dest)]
            if self.vignette:
                signal /= (1 + self.vignette * r2[:, :, None]) ** 2
            sigma = np.sqrt(self.rgb_sigma**2 + self.shot_noise**2 * signal)
            rgb = np.rint(signal + rng.normal(0, sigma)).clip(0, 255).astype(np.uint8)
        if (
            self.depth_sigma_m
            or self.dropout
            or self.depth_step_m
            or self.edge_dropout
            or self.depth_sigma_per_m2
        ):
            sigma = self.depth_sigma_m + self.depth_sigma_per_m2 * depth.astype(float) ** 2
            measured = depth + rng.normal(0, sigma)
            if self.depth_step_m:
                measured = np.rint(measured / self.depth_step_m) * self.depth_step_m
            keep = 1 - self.dropout
            if self.edge_dropout:
                edge = np.zeros(depth.shape, dtype=bool)
                for axis in (0, 1):
                    d = np.abs(np.diff(depth, axis=axis)) > 0.02
                    a = [slice(None), slice(None)]
                    a[axis] = slice(1, None)
                    edge[tuple(a)] |= d
                    a[axis] = slice(None, -1)
                    edge[tuple(a)] |= d
                keep *= 1 - self.edge_dropout * edge
            valid = (
                (depth > 0)
                & (measured >= cam.near)
                & (measured <= cam.far)
                & (rng.random(depth.shape) >= 1 - keep)
            )
            depth = np.where(valid, measured, 0).astype(depth.dtype)
        return Frame(rgb, depth, ids, normal)


def sensor_profile(name):
    """Load effects and shutter settings. Camera placement and intrinsics stay with the scene."""
    path = (
        Path(__file__).with_name("freiburg1-room.json") if name == "freiburg1-room" else Path(name)
    )
    data = json.loads(path.read_text())
    if data.get("format") != "robographics.sensor/1":
        raise ValueError("Expected a robographics.sensor/1 profile")
    return SensorEffects(**data["effects"]), Shutter(**data["shutter"])


class SensorRenderer:
    """Batch simultaneous views by resolution and reuse the render targets."""

    def __init__(self, **options):
        self.options = options
        self.renderers = {}

    def render(self, scene, calibrations):
        """Return a named frame per calibrated view, preserving request order."""
        from robographics import Renderer

        groups = {}
        for name, cal in calibrations.items():
            camera = calibrated_camera(cal)
            groups.setdefault((cal["width"], cal["height"]), {})[name] = camera
        frames = {}
        for size, cameras in groups.items():
            if size not in self.renderers:
                self.renderers[size] = Renderer(*size, **self.options)
            batch = self.renderers[size].render_batch(scene, tuple(cameras.values()))
            for i, name in enumerate(cameras):
                frames[name] = Frame(*(channel[i] for channel in batch))
        return {name: frames[name] for name in calibrations}
