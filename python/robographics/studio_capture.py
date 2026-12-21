"""Shared Studio camera, material, sensor and timing controls for preview and export."""

import json
import shutil
import subprocess
from copy import copy
from dataclasses import replace
from time import perf_counter

import numpy as np

from .core import Camera, Frame, Material
from .exposure import Shutter
from .flow import recorded_surfaces, surface_flow
from .sensors import SensorEffects
from .training import _attached
from .variation import vary
from .viewer import orbit

FINISHES = {
    "copper": Material((211, 130, 78), 0.23, 0.87, "brushed"),
    "ceramic": Material((240, 239, 220), 0.17),
    "rubber": Material((45, 48, 55), 0.86, 0, "rubber"),
    "oak": Material((181, 120, 75), 0.5, 0, "oak"),
    "teal": Material((14, 156, 156), 0.32, 0.26),
}


def number(params, name, default, lo, hi, integer=False):
    v = (int if integer else float)(params.get(name, default))
    if not lo <= v <= hi:
        raise ValueError(f"Out of range: {name}")
    return v


def cameras(key, rig, motion):
    base = rig.camera
    target = base.target
    r = np.linalg.norm(np.subtract(base.eye, target))
    views = {
        "overview": base,
        "front": replace(base, eye=tuple(np.add(target, [0, -r, 0.1 * r]))),
        "overhead": replace(base, eye=tuple(np.add(target, [0, -0.001 * r, r])), up=(0, 1, 0)),
    }
    mount = None
    if key in ("team_push", "solo_push"):
        for k in ("left", "right"):
            views[k] = Camera((0, -0.18, 0.625), (0, -0.66, 0.36), fovy=70, near=0.003)
        return {k: views[k] for k in ("overview", "overhead", "left", "right")}, {
            "left": "left.base",
            "right": "right.base",
        }
    if key == "team_lift":
        for name in ("left", "right"):
            views[name] = Camera((-0.015, -0.062, 0.032), (0.035, 0, 0), fovy=74, near=0.001)
        return {k: views[k] for k in ("overview", "overhead", "left", "right")}, {
            "left": "probe.0",
            "right": "probe.1",
        }
    if key == "stairs":
        views["dog"] = Camera((0, -0.4, 0.51), (0, -1, 0.11), fovy=65, near=0.002)
        return views, {"dog": "base"}
    if key == "pack":
        views["dog 1"] = Camera((0, -0.40, 0.51), (0, -1, 0.11), fovy=65, near=0.002)
        return views, {"dog 1": "0.base"}
    if key == "parallel":
        wrist = Camera((0.11, -0.29, 0.204), (0.11, -0.166, 0.112), fovy=78, near=0.002)
        return {"overview": base, "front": views["front"], "wrist A": wrist, "wrist B": wrist}, {
            "wrist A": "wrist",
            "wrist B": "B.wrist",
        }
    if key in ("warehouse", "weak"):
        views["front"] = Camera((0.53, -0.87, 1.21), (0.16, 0, 0.87), fovy=32)
        views["overhead"] = Camera((0.33, -0.31, 1.76), (0.15, 0, 0.76), up=(0, 1, 0), fovy=39)
        mount = "wrist"
        tool = Camera((0.11, -0.29, 0.204), (0.11, -0.166, 0.112), fovy=78, near=0.002)
    elif key == "kitchen":
        mount = "probe.0"
        tool = Camera((0, -0.072, 0.046), (0, 0, -0.045), fovy=78, near=0.001)
    elif key in ("gripper", "workbench"):
        mount = "jaws.left"
        tool = Camera((-0.05, -0.094, 0.087), (0, 0, 0.025), fovy=66, near=0.001)
    elif key == "door":
        mount = "probe.0"
        tool = Camera((0.107, -0.067, 0.06), (0.16, 0, 0), fovy=78, near=0.001)
    else:
        tool = replace(base, eye=tuple(np.add(target, [r, 0, 0.15 * r])))
    views["wrist" if mount else "side"] = tool
    return views, ({"wrist": mount} if mount else {})


def appearance(rig, ident, material, seed):
    result = rig.scene
    if material != "original":
        if material not in FINISHES or not ident:
            raise ValueError("Pick a visible part first")
        result = copy(result)
        result._parts = {
            mesh: [(t, FINISHES[material].pack(ident) if p[3] == ident else p) for t, p in parts]
            for mesh, parts in rig.scene._parts.items()
        }
    if seed >= 0:
        result = vary(
            result,
            [rig.camera],
            seed=seed,
            center=result.light.target,
            radius=result.light.radius / 2.5,
            camera_jitter=0,
        ).scene
    return result, result.light


def flow_color(flow):
    xy, valid, _ = flow
    phase = np.arctan2(xy[..., 1], xy[..., 0])
    speed = np.minimum(1, np.linalg.norm(xy, axis=-1) / 6)
    colors = 0.5 + 0.5 * np.cos(phase[..., None] - np.array([0, 2.094, 4.189]))
    rgb = 20 + speed[..., None] * (45 + 185 * colors)
    rgb[~valid] = 0
    return rgb.astype(np.uint8)


class Capture:
    def __init__(self, studio, p, *, multi=False):
        key = p.get("scene", "workbench")
        rig, motion, light = studio.load(key, p.get("geometry", "detailed"))
        self.rig = rig
        self.motion = motion
        self.index = number(p, "frame", 0, 0, len(motion.frames) - 1, True)
        self.seed = number(p, "variant", -1, -1, 2**31 - 1, True)
        rig.scene.light = light
        scene, variant_light = studio.appearance(
            rig, number(p, "part", 0, 0, 16777215, True), p.get("finish", "original"), self.seed
        )
        if self.seed >= 0:
            # Preserve the selected variant when users subsequently adjust lighting.
            light = variant_light
        self.scene = scene
        a = np.deg2rad(number(p, "angle", 0, -180, 180))
        x, y, z = light.direction
        warm = number(p, "warm", 0, -1, 1)
        scene.light = replace(
            light,
            direction=(x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), z),
            rotation=light.rotation + a,
            intensity=light.intensity * number(p, "power", 3.2, 0, 8) / 3.2,
            color=tuple(np.multiply(light.color, (1 + 0.35 * warm, 1, 1 - 0.5 * warm))),
            softness=number(p, "soft", light.softness, 0, 5),
        )
        views, mounts = cameras(key, rig, motion)
        shot = p.get("shot", "overview")
        if shot not in views:
            raise ValueError("Unknown camera")
        offsets = json.loads(p.get("offsets", "{}"))
        if not isinstance(offsets, dict) or not offsets.keys() <= views.keys():
            raise ValueError("Unknown camera adjustment")
        offsets[shot] = p
        for name, settings in offsets.items():
            if not isinstance(settings, dict):
                raise TypeError("Invalid camera adjustment")
            cam = views[name]
            yaw = np.deg2rad(number(settings, "yaw", 0, -360, 360))
            pitch = np.deg2rad(number(settings, "pitch", 0, -85, 85))
            zoom = number(settings, "zoom", 1, 0.3, 4)
            if yaw or pitch or zoom != 1:
                cam = orbit(cam, yaw, pitch, zoom)
            right, down = (
                number(settings, "shiftX", 0, -100, 100),
                number(settings, "shiftY", 0, -100, 100),
            )
            axes = np.asarray(cam.calibration(16, 10)["camera_to_world_cv"])[:3, :2]
            delta = (axes @ [right, down]) * 0.01 * np.linalg.norm(np.subtract(cam.target, cam.eye))
            views[name] = replace(
                cam,
                eye=tuple(cam.eye + delta),
                target=tuple(cam.target + delta),
                exposure=2.0 ** number(settings, "exposure", 0, -3, 3),
                fovy=number(settings, "fov", cam.fovy, 12, 110),
            )
        self.views = views if multi else {shot: views[shot]}
        self.mounts = {k: v for k, v in mounts.items() if k in self.views}
        sensor = p.get("sensor", "ideal")
        if sensor == "ideal":
            self.effects, self.shutter = SensorEffects(), Shutter()
        elif sensor == "freiburg1-room":
            self.effects, self.shutter = studio.measured
        elif sensor == "wide":
            self.effects, self.shutter = (
                SensorEffects(inverse_k1=0.14, vignette=0.32, shot_noise=0.24, edge_dropout=0.2),
                Shutter(),
            )
        else:
            raise ValueError("Unknown sensor preset")

    def poses(self, frame):
        return [
            _attached(c, frame[self.mounts[k]]) if k in self.mounts else c
            for k, c in self.views.items()
        ]

    def capture(self, renderer, *, flow=False, photo=None):
        motion = self.motion
        i = self.index

        def position(t):
            self.transforms = motion.sample(self.rig, t)

        batch = self.shutter.render(
            renderer,
            self.scene,
            lambda _: self.poses(self.transforms),
            i / motion.hz,
            position,
            photo=photo,
        )
        cams = self.poses(motion.frames[i])
        cal = [c.calibration(renderer.width, renderer.height) for c in cams]
        clean = [Frame(*(a[j] for a in batch)) for j in range(len(cams))]
        frames = [
            self.effects.apply(f, c, seed=[max(0, self.seed), i, j])
            for j, (f, c) in enumerate(zip(clean, cal, strict=True))
        ]
        flows = []
        if flow and i + 1 < len(motion.frames) and not self.effects.inverse_k1:
            next_views = self.poses(motion.frames[i + 1])
            motion.apply(self.rig, i + 1)
            try:
                nxt = renderer.render_batch(self.scene, next_views)
            finally:
                motion.apply(self.rig, i)
            tr = {
                k: (motion.frames[i][v], motion.frames[i + 1][v]) if v else (np.eye(4), np.eye(4))
                for k, v in self.rig.tracking.items()
            }
            surfaces = recorded_surfaces(self.rig.recording, motion, i)
            for j, cam in enumerate(next_views):
                flows.append(
                    surface_flow(
                        clean[j],
                        Frame(*(a[j] for a in nxt)),
                        cal[j],
                        cam.calibration(renderer.width, renderer.height),
                        tr,
                        surfaces,
                    )
                )
        return frames, cams, cal, flows


def gpu_metrics():
    tool = shutil.which("nvidia-smi")
    if not tool:
        return []
    try:
        raw = subprocess.check_output(
            [
                tool,
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout=3,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return [line.split(", ") for line in raw.splitlines()]
    except (subprocess.SubprocessError, OSError):
        return []


def benchmark(plan, renderer, count):
    times = []
    start = plan.index
    for j in range(-2, count):
        plan.index = (start + j) % len(plan.motion.frames)
        t = perf_counter()
        plan.capture(renderer)
        if j >= 0:
            times.append(1000 * (perf_counter() - t))
    n = len(plan.views)
    return {
        "ms": times,
        "p50": float(np.median(times)),
        "p95": float(np.percentile(times, 95)),
        "fps": 1000 * n / float(np.mean(times)),
        "views": n,
        "parts": plan.scene.part_count,
        "triangles": plan.scene.triangle_count,
        "gpu": gpu_metrics(),
        "adapter": renderer.adapter,
    }
