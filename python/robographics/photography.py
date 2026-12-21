"""Optional Cycles rendering of the current RoboGraphics scene and calibrated cameras."""

import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .core import Camera
from .liquid import LiquidSurface


@dataclass(frozen=True)
class OpticalMaterial:
    """Dielectric transmission and microstructure for one instance in a photo."""

    transmission: float = 0.0
    ior: float = 1.5
    roughness: float | None = None
    wear: float = 0.08
    color: tuple | None = None
    normal_map: str | None = None

    def __post_init__(self):
        if (
            not 0 <= self.transmission <= 1
            or not 1 <= self.ior <= 3
            or not 0 <= self.wear <= 1
            or self.roughness is not None
            and not 0 <= self.roughness <= 1
        ):
            raise ValueError("Invalid optical properties")
        if self.color is not None and (
            np.shape(self.color) != (3,) or not all(0 <= x <= 1 for x in self.color)
        ):
            raise ValueError("Expected three linear color factors between zero and one")


GLASS = OpticalMaterial(1.0, 1.52, 0.035, 0.02, (0.99, 1.0, 1.0))
WATER = OpticalMaterial(1.0, 1.333, 0.045, 0.0, (0.90, 0.985, 1.0))


def executable():
    return shutil.which(os.environ.get("ROBOGRAPHICS_BLENDER", "blender"))


def _snapshot(folder, scene, optics):
    from PIL import Image

    parts = []
    seen = set()
    for index, (mesh, placements) in enumerate(scene._parts.items()):
        corners = np.frombuffer(mesh._data, dtype="<f4").reshape(-1, 3, 6)
        p = corners[:, :, :3]
        live = np.any(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) != 0, axis=1)
        if not live.any():
            continue
        name = f"mesh{index}"
        np.save(folder / (name + ".npy"), corners[live])
        if mesh._surface is not None:
            uv, images = mesh._surface
            coords = np.frombuffer(uv, dtype="<f4").reshape(-1, 3, 2)[live].copy()
            coords[:, :, 1] = 1.0 - coords[:, :, 1]
            np.save(folder / (name + "-uv.npy"), coords)
            for j, (w, h, data) in enumerate(images):
                Image.frombytes("RGBA", (w, h), data).save(folder / f"{name}-{j}.png")
        instances = []
        for t, paint in placements:
            if not np.any(t[:3, :3]):
                continue
            if not np.isfinite(t).all():
                raise ValueError("Nonfinite placement")
            ident = paint[3]
            seen.add(ident)
            default = WATER if isinstance(mesh, LiquidSurface) else OpticalMaterial()
            if hasattr(mesh, "optics"):
                default = mesh.optics
                # Cycles models transmission explicitly instead of the raster coverage mask.
                paint = paint.copy()
                paint[6] = int(paint[6])
            spec = asdict(optics.get(ident, default))
            if spec["normal_map"]:
                if mesh._surface is None:
                    raise ValueError("Normal maps require UV coordinates")
                spec["normal_map"] = str(Path(spec["normal_map"]).resolve(strict=True))
            instances.append([t.tolist(), paint, spec])
        if instances:
            parts.append(
                {"name": name, "textured": mesh._surface is not None, "instances": instances}
            )
    if not parts or not set(optics) <= seen:
        raise ValueError("Empty scene or unknown optical material instance")
    return parts


def photograph(
    scene,
    cameras,
    *,
    width=960,
    height=600,
    samples=32,
    bounces=8,
    environment=None,
    strength=0.6,
    materials=None,
    device="CPU",
    seed=42,
    denoise=True,
    timeout=300,
):
    """Return V x H x W x 3 uint8 sRGB. Render all viewpoints in one isolated Blender job."""
    from PIL import Image

    binary = executable()
    if not binary:
        raise RuntimeError("Set ROBOGRAPHICS_BLENDER to a Blender 4.5 executable")
    if (
        any(type(v) is not int for v in (width, height, samples, bounces, seed))
        or not 4 <= min(width, height) <= max(width, height) <= 8192
        or not 1 <= samples <= 4096
        or not 1 <= bounces <= 64
        or not 0 <= seed < 2**31
        or not 0 <= strength <= 100
        or device not in ("CPU", "CUDA", "OPTIX")
    ):
        raise ValueError("Invalid photo dimensions, sampling settings or device")
    cams = [cameras] if isinstance(cameras, Camera) else list(cameras)
    if not cams:
        raise ValueError("Expected at least one camera")
    if environment:
        environment = str(Path(environment).resolve(strict=True))
    with TemporaryDirectory(prefix="robographics-photo-") as tmp:
        root = Path(tmp)
        spec = {
            "cameras": [c.calibration(width, height) for c in cams],
            "parts": _snapshot(root, scene, materials or {}),
            "light": asdict(scene.light),
            "environment": environment,
            "strength": strength,
            "samples": samples,
            "seed": seed,
            "device": device,
            "bounces": bounces,
            "denoise": denoise,
        }
        (root / "setup.json").write_text(json.dumps(spec, allow_nan=False))
        job = Path(__file__).with_name("_cycles.py")
        cmd = [
            binary,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--threads",
            "8",
            "--python-exit-code",
            "1",
            "--python",
            str(job),
            "--",
            str(root),
        ]
        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
                text=True,
                errors="replace",
            )
        except subprocess.TimeoutExpired as e:
            raise RuntimeError("Cycles render exceeded the time limit") from e
        if result.returncode != 0:
            raise RuntimeError("Cycles render failed. " + result.stdout[-1400:])
        pixels = []
        for i in range(len(cams)):
            with Image.open(root / f"{i}.png") as im:
                pixels.append(np.asarray(im.convert("RGB")))
        return np.stack(pixels)
