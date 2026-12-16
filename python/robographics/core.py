"""Metric scene geometry, calibration, materials and native readback."""

from dataclasses import dataclass
from itertools import islice
from typing import NamedTuple

import numpy as np

from ._native import Engine

_FINISH = ("plain", "oak", "oak_cross", "brushed", "stone")


def _vector(v):
    a = np.asarray(v, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Expected a finite three-vector")
    return a


def unit(v):
    v = _vector(v)
    length = np.linalg.norm(v)
    if length < 1e-10:
        raise ValueError("Expected a nonzero direction")
    return v / length


def pose(center=(0, 0, 0), rotation=None):
    """Local to world rigid transform. Axes occupy columns, translation is in metres."""
    t = np.eye(4)
    t[:3, 3] = _vector(center)
    if rotation is not None:
        r = np.asarray(rotation, dtype=float)
        if (
            r.shape != (3, 3)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or np.linalg.det(r) < 0
        ):
            raise ValueError("Expected a right-handed orthonormal rotation")
        t[:3, :3] = r
    return t


def _view(eye, forward, up):
    right = unit(np.cross(forward, _vector(up)))
    rotation = np.stack((right, np.cross(right, forward), forward))
    view = np.eye(4)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ eye
    return view


@dataclass(frozen=True)
class Camera:
    eye: tuple
    target: tuple
    up: tuple = (0, 0, 1)
    fovy: float = 42.0
    near: float = 0.005
    far: float = 100.0
    exposure: float = 1.0

    def matrix(self, width, height):
        """Return world to WebGPU clip coordinates, with positive axial depth."""
        if not (
            0 < self.fovy < 179 and 0 < self.near < self.far < np.inf and 0 < self.exposure < np.inf
        ):
            raise ValueError("Invalid camera frustum or exposure")
        eye = _vector(self.eye)
        f = unit(_vector(self.target) - eye)
        fy = 1 / np.tan(np.deg2rad(self.fovy / 2))
        z = self.far / (self.far - self.near)
        projection = np.array(
            [[fy * height / width, 0, 0, 0], [0, fy, 0, 0], [0, 0, z, -self.near * z], [0, 0, 1, 0]]
        )
        return projection @ _view(eye, f, self.up)


@dataclass(frozen=True)
class Light:
    """Direction from surface to light. Shadow volume centered at target."""

    direction: tuple = (-0.6, -0.45, 1)
    target: tuple = (0, 0, 0)
    radius: float = 1.0
    intensity: float = 3.2

    def matrix(self):
        if not (0 < self.radius < np.inf and 0 <= self.intensity < np.inf):
            raise ValueError("Invalid light")
        v = unit(self.direction)
        r = self.radius
        up = (0, 1, 0) if abs(v[2]) > 0.97 else (0, 0, 1)
        return np.diag([1 / r, 1 / r, 0.25 / r, 1]) @ _view(
            _vector(self.target) + 2 * r * v, -v, up
        )


@dataclass(frozen=True)
class Material:
    """sRGB byte color with GGX roughness, metallic fraction and optional procedural finish."""

    color: tuple = (175, 185, 194)
    roughness: float = 0.52
    metallic: float = 0.0
    finish: str = "plain"
    scale: float = 1.0

    def pack(self, instance):
        c = _vector(self.color)
        if (
            np.any(c < 0)
            or np.any(c > 255)
            or not (
                0.05 <= self.roughness <= 1 and 0 <= self.metallic <= 1 and 0 < self.scale < np.inf
            )
        ):
            raise ValueError("Invalid material")
        if type(instance) is not int or not 1 <= instance <= 16777215:
            raise ValueError("IDs must be integers between 1 and 16777215")
        return [
            *(c / 255) ** 2.2,
            instance,
            self.roughness,
            self.metallic,
            _FINISH.index(self.finish),
            self.scale,
        ]


class Mesh:
    """Immutable triangle list with per-corner normals. Reuse the object for instancing."""

    def __init__(self, vertices, faces, normals=None):
        p = np.asarray(vertices, dtype=float)
        f = np.asarray(faces)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or f.dtype.kind not in "iu"
            or np.min(f) < 0
            or np.max(f) >= len(p)
        ):
            raise ValueError("Expected vertices and valid triangle indices")
        corners = p[f]
        if normals is None:
            n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            n = np.broadcast_to(n[:, None, :], corners.shape)
        else:
            n = np.asarray(normals, dtype=float)
            if n.shape != p.shape:
                raise ValueError("Expected one normal per vertex")
            n = n[f]
        lengths = np.linalg.norm(n, axis=2, keepdims=True)
        if np.any(lengths == 0):
            raise ValueError("Zero normal or degenerate triangle")
        data = np.concatenate([corners, n / lengths], axis=-1).reshape(-1, 6).astype("<f4")
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite vertex data")
        self._data = data.tobytes()
        self.triangles = len(f)


class Scene:
    """Repeated meshes are grouped automatically. Set returned part poses between frames."""

    def __init__(self, light=Light()):
        self.light = light
        self._parts = {}

    @property
    def part_count(self):
        """Number of mesh placements, including repeated parts."""
        return sum(len(parts) for parts in self._parts.values())

    @property
    def mesh_count(self):
        """Number of distinct mesh buffers in the scene layout."""
        return len(self._parts)

    @property
    def triangle_count(self):
        """Total triangles per pass before clipping, including every placement."""
        return sum(mesh.triangles * len(parts) for mesh, parts in self._parts.items())

    def add(self, mesh, material=Material(), transform=None, *, instance):
        if not isinstance(mesh, Mesh):
            raise TypeError("Expected a Mesh")
        transform = pose() if transform is None else np.array(transform, dtype=float, copy=True)
        if transform.shape != (4, 4):
            raise ValueError("Expected a 4x4 pose")
        self._parts.setdefault(mesh, []).append((transform, material.pack(instance)))
        return transform


class Frame(NamedTuple):
    rgb: np.ndarray
    depth: np.ndarray
    instance: np.ndarray
    normal: np.ndarray


class CameraBatch:
    """Snapshot of ordered pinhole calibrations. Reusable across poses and lighting changes."""

    def __init__(self, width, height, cameras):
        self._size = (width, height)
        # The shader uses 44 floats. Each uniform starts at a 256-byte boundary.
        rows = np.zeros((len(cameras), 64), dtype="<f4")
        for row, camera in zip(rows, cameras, strict=True):
            if not isinstance(camera, Camera):
                raise TypeError("Expected Camera objects")
            eye = _vector(camera.eye)
            row[:16] = camera.matrix(width, height).T.ravel()
            row[32:35] = eye
            row[35] = camera.exposure
            row[36:39] = unit(_vector(camera.target) - eye)
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite camera")
        rows.setflags(write=False)
        self._rows = rows

    def __len__(self):
        return len(self._rows)


class Renderer:
    """GPU resources stay allocated across calls. Use one renderer per rendering thread."""

    def __init__(self, width=640, height=480, *, shadow_size=1024):
        self._gpu = Engine(width, height, shadow_size)
        self.width, self.height = width, height
        self.adapter = self._gpu.adapter
        self._scene = None
        self._layout = None

    def _upload(self, scene, layout):
        if not layout:
            raise ValueError("Add geometry before rendering")
        parts = [item for group in scene._parts.values() for item in group]
        self._gpu.upload(
            b"".join(mesh._data for mesh, _ in layout),
            [(mesh.triangles * 3, n) for mesh, n in layout],
        )
        self._poses = [part[0] for part in parts]
        self._rows = np.empty((len(parts), 24), dtype="<f4")
        self._rows[:, 16:] = [part[1] for part in parts]
        self._layout = layout
        self._scene = scene

    @property
    def max_batch_size(self):
        """View limit per submission, bounded by texture layers and aligned staging memory."""
        return self._gpu.max_batch_size

    def prepare_cameras(self, cameras):
        """Cache a fixed group of cameras at this resolution."""
        if isinstance(cameras, CameraBatch):
            if cameras._size != (self.width, self.height):
                raise ValueError("Camera batch resolution differs from renderer")
            batch = cameras
        else:
            batch = tuple(islice(cameras, self.max_batch_size + 1))
        if not 1 <= len(batch) <= self.max_batch_size:
            raise ValueError(
                f"Expected 1 to {self.max_batch_size} cameras. Use iter_batches for longer sequences"
            )
        if isinstance(batch, CameraBatch):
            return batch
        return CameraBatch(self.width, self.height, batch)

    def _capture(self, scene, cameras, full):
        batch = self.prepare_cameras(cameras)
        layout = tuple((mesh, len(group)) for mesh, group in scene._parts.items())
        if self._scene is not scene or layout != self._layout:
            self._upload(scene, layout)
        light = scene.light
        uniforms = batch._rows.copy()
        uniforms[:, 16:32] = light.matrix().T.ravel()
        uniforms[:, 39] = light.radius
        uniforms[:, 40:43] = unit(light.direction)
        uniforms[:, 43] = light.intensity
        transforms = np.asarray(self._poses)
        self._rows[:, :16] = transforms.transpose(0, 2, 1).reshape(-1, 16)
        if not np.isfinite(self._rows).all() or not np.isfinite(uniforms).all():
            raise ValueError("Nonfinite scene")
        color, data, packed_normals = self._gpu.render(
            uniforms.tobytes(), self._rows.tobytes(), full
        )
        shape = (len(batch), self.height, self.width)
        rgb = np.frombuffer(color, np.uint8).reshape(*shape, 3)
        if not full:
            return rgb
        count = len(batch) * self.height * self.width
        depth = np.frombuffer(data, "<f4", count).reshape(shape)
        ids = np.frombuffer(data, "<u4", count, 4 * count).reshape(shape)
        normals = np.frombuffer(packed_normals, "<f4").reshape(*shape, 3)
        return Frame(rgb, depth, ids, normals)

    def rgb_batch(self, scene, cameras):
        """Read only colors, in camera order, as a B × H × W × 3 uint8 array."""
        return self._capture(scene, cameras, False)

    def render_batch(self, scene, cameras):
        """Render a single pose from multiple cameras. Every channel starts with a view axis."""
        return self._capture(scene, cameras, True)

    def iter_batches(self, scene, cameras, *, chunk_size=None, rgb_only=False):
        """Stream bounded batches of views. Keep the scene fixed while iterating."""
        n = self.max_batch_size if chunk_size is None else chunk_size
        if type(n) is not int or not 1 <= n <= self.max_batch_size:
            raise ValueError(f"Expected chunk_size from 1 to {self.max_batch_size}")
        source = iter(cameras)
        while group := tuple(islice(source, n)):
            yield self._capture(scene, group, not rgb_only)

    def rgb(self, scene, camera):
        """Read only the color attachment as HWC uint8."""
        return self.rgb_batch(scene, (camera,))[0]

    def render(self, scene, camera):
        """Return aligned RGB, axial depth in metres, object IDs and world-space normals."""
        return Frame(*(a[0] for a in self.render_batch(scene, (camera,))))
