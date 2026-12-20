"""Metric scene geometry, calibration, materials and native readback."""

from dataclasses import dataclass
from itertools import islice
from typing import NamedTuple

import numpy as np

from ._native import Engine

_FINISH = ("plain", "oak", "oak_cross", "brushed", "stone", "fabric", "rubber")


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
    intrinsics: tuple | None = None
    ortho_height: float | None = None

    def calibration(self, width, height):
        """Rectified perspective calibration, with right/down/forward sensor axes."""
        if self.ortho_height is not None or any(
            type(v) is not int or v < 1 for v in (width, height)
        ):
            raise ValueError("Expected a perspective camera and positive image dimensions")
        self.matrix(width, height)
        forward = unit(np.subtract(self.target, self.eye))
        right = unit(np.cross(forward, self.up))
        rotation = np.column_stack((right, np.cross(forward, right), forward))
        f = float(height / (2 * np.tan(np.deg2rad(self.fovy / 2))))
        fx, fy, cx, cy = (
            self.intrinsics
            if self.intrinsics is not None
            else (f, f, (width - 1) / 2, (height - 1) / 2)
        )
        return {
            "width": width,
            "height": height,
            "K": [[float(fx), 0, float(cx)], [0, float(fy), float(cy)], [0, 0, 1]],
            "camera_to_world_cv": pose(self.eye, rotation).tolist(),
            "near_clip_m": float(self.near),
            "far_clip_m": float(self.far),
            "exposure": float(self.exposure),
        }

    def matrix(self, width, height):
        """Return world to WebGPU clip coordinates, with positive axial depth."""
        if not (
            0 < self.fovy < 179 and 0 < self.near < self.far < np.inf and 0 < self.exposure < np.inf
        ):
            raise ValueError("Invalid camera frustum or exposure")
        eye = _vector(self.eye)
        f = unit(_vector(self.target) - eye)
        if self.ortho_height is not None:
            if self.intrinsics is not None or not 0 < self.ortho_height < np.inf:
                raise ValueError("Use a positive orthographic height without intrinsics")
            sy = 2 / self.ortho_height
            z = 1 / (self.far - self.near)
            projection = np.array(
                [
                    [sy * height / width, 0, 0, 0],
                    [0, sy, 0, 0],
                    [0, 0, z, -self.near * z],
                    [0, 0, 0, 1],
                ]
            )
        else:
            sy = 1 / np.tan(np.deg2rad(self.fovy / 2))
            sx, dx, dy = sy * height / width, 0, 0
            if self.intrinsics is not None:
                values = np.asarray(self.intrinsics, dtype=float)
                if values.shape != (4,) or not np.isfinite(values).all() or min(values[:2]) <= 0:
                    raise ValueError("Expected (fx, fy, cx, cy) with positive focal lengths")
                fx, fy, cx, cy = values
                sx, sy = 2 * fx / width, 2 * fy / height
                dx, dy = 2 * (cx + 0.5) / width - 1, 1 - 2 * (cy + 0.5) / height
            z = self.far / (self.far - self.near)
            projection = np.array(
                [[sx, 0, dx, 0], [0, sy, dy, 0], [0, 0, z, -self.near * z], [0, 0, 1, 0]]
            )
        return projection @ _view(eye, f, self.up)


@dataclass(frozen=True)
class Light:
    """Direction from surface to light. Shadow volume centered at target."""

    direction: tuple = (-0.6, -0.45, 1)
    target: tuple = (0, 0, 0)
    radius: float = 1.0
    intensity: float = 3.2
    color: tuple = (1.0, 0.93, 0.84)
    sky: tuple = (0.51, 0.58, 0.71)
    ground: tuple = (0.13, 0.11, 0.10)
    reflection: float = 1.0
    rotation: float = 0.0
    softness: float = 1.4
    fill: tuple = (0.0, 0.0, 0.0)

    def environment(self):
        """Linear RGB radiance, studio rotation (radians) and shadow filter radius."""
        values = np.array(
            [
                *_vector(self.color),
                self.softness,
                *_vector(self.sky),
                self.reflection,
                *_vector(self.ground),
                self.rotation,
                *_vector(self.fill),
                0.0,
            ],
            dtype=float,
        )
        if not np.isfinite(values).all() or np.any(np.delete(values, 11) < 0):
            raise ValueError("Expected finite nonnegative lighting and a finite rotation")
        return values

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
    opacity: float = 1.0
    blend_texture: bool = False

    def pack(self, instance):
        c = _vector(self.color)
        if (
            type(self.blend_texture) is not bool
            or not 0 <= self.opacity <= 1
            or np.any(c < 0)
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
            _FINISH.index(self.finish) + 0.5 * (1 - self.opacity) + 8 * self.blend_texture,
            self.scale,
        ]


_WHITE = (1, 1, bytes([255] * 4))


def _image(value):
    if value is None:
        return _WHITE
    pixels = np.asarray(value)
    if (
        pixels.ndim != 3
        or pixels.shape[2] not in (3, 4)
        or pixels.dtype != np.uint8
        or min(pixels.shape[:2]) < 1
        or max(pixels.shape[:2]) > 8192
    ):
        raise ValueError("Expected a uint8 RGB or RGBA texture up to 8192 pixels per side")
    if pixels.shape[2] == 3:
        pixels = np.pad(pixels, ((0, 0), (0, 0), (0, 1)), constant_values=255)
    h, w = pixels.shape[:2]
    return w, h, pixels.tobytes()


class Mesh:
    """Immutable triangle list with per-corner normals. Reuse the object for instancing."""

    def __init__(
        self, vertices, faces, normals=None, *, uv=None, texture=None, metallic_roughness=None
    ):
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
        self._surface = None
        if uv is not None or texture is not None or metallic_roughness is not None:
            coords = np.asarray(uv, dtype="<f4")
            if coords.shape != (len(p), 2) or not np.isfinite(coords).all():
                raise ValueError("Texture mapping requires finite N x 2 UV coordinates")
            self._surface = (coords[f].tobytes(), (_image(texture), _image(metallic_roughness)))
        self._data = data.tobytes()
        self.triangles = len(f)
        self._coarse = None

    def with_lod(self, coarse):
        """Return a mesh with an untextured lower triangle count alternative."""
        from copy import copy

        if (
            not isinstance(coarse, Mesh)
            or coarse.triangles >= self.triangles
            or coarse._surface
            or self._surface
        ):
            raise ValueError("LOD requires a simpler untextured mesh")
        result = copy(self)
        result._coarse = coarse._data
        return result


class DynamicMesh(Mesh):
    """Fixed triangle slots with changing positions, face normals and optional tears."""

    def __init__(self, vertices, faces):
        self._faces = np.array(faces, copy=True)
        self.triangles = len(self._faces)
        self._shape = np.shape(vertices)
        if (
            len(self._shape) != 2
            or self._shape[1] != 3
            or not self.triangles
            or self._faces.shape != (self.triangles, 3)
            or self._faces.dtype.kind not in "iu"
            or self._faces.min() < 0
            or self._faces.max() >= self._shape[0]
        ):
            raise ValueError("Expected vertices and valid triangle indices")
        self._surface = self._coarse = None
        self.version = 0
        self.update(vertices)

    def with_lod(self, coarse):
        raise ValueError("Dynamic meshes require full resolution")

    def update(self, vertices, *, intact=None):
        """Supply local vertices and an optional boolean per triangle. Missing faces collapse."""
        p = np.asarray(vertices, dtype=float)
        if p.shape != self._shape or not np.isfinite(p).all():
            raise ValueError("Expected finite vertices with the original shape")
        a = p[self._faces]
        if intact is not None:
            mask = np.asarray(intact)
            if mask.shape != (self.triangles,) or mask.dtype.kind != "b":
                raise ValueError("Expected one boolean per triangle")
            a[~mask] = 0
        n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
        lengths = np.linalg.norm(n, axis=1)
        n[lengths == 0] = (0, 0, 1)
        n /= np.where(lengths == 0, 1, lengths)[:, None]
        packed = np.empty((self.triangles, 3, 6), dtype="<f4")
        packed[:, :, :3] = a
        packed[:, :, 3:] = n[:, None, :]
        if not np.isfinite(packed).all():
            raise ValueError("Invalid vertex data")
        self._data = packed.tobytes()
        self.version += 1


class Scene:
    """Repeated meshes are grouped automatically. Set returned part poses between frames."""

    def __init__(self, light=Light()):
        self.light = light
        self._parts = {}
        self._arrays = {}
        self._revision = 0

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
        self._revision += 1
        return transform

    def place(self, source, transform=None, *, id_offset=0):
        """Place a snapshot of a scene with shared meshes and independent poses and IDs."""
        if not isinstance(source, Scene) or source is self or type(id_offset) is not int:
            raise ValueError("Expected a separate Scene and integer ID offset")
        t = pose() if transform is None else np.asarray(transform, float)
        if t.shape != (4, 4) or not np.isfinite(t).all():
            raise ValueError("Invalid placement transform")
        if any(
            not 1 <= p[3] + id_offset <= 16777215
            for group in source._parts.values()
            for _, p in group
        ):
            raise ValueError("Shifted IDs outside the instance range")
        groups = []
        for mesh, parts in source._parts.items():
            poses = t @ np.asarray([x for x, _ in parts])
            target = self._parts.setdefault(mesh, [])
            self._arrays[mesh, len(target)] = poses
            for x, (_, paint) in zip(poses, parts, strict=True):
                material = paint.copy()
                material[3] += id_offset
                target.append((x, material))
            groups.append(poses)
        self._revision += 1
        return groups

    def add_instances(self, mesh, count, material=Material(), *, instance):
        """Return live contiguous pose matrices for a group sharing one material and ID."""
        if not isinstance(mesh, Mesh) or type(count) is not int or count < 1:
            raise ValueError("Expected a mesh and a positive instance count")
        packed = material.pack(instance)
        poses = np.repeat(np.eye(4)[None], count, axis=0)
        parts = self._parts.setdefault(mesh, [])
        self._arrays[mesh, len(parts)] = poses
        parts.extend((t, packed) for t in poses)
        self._revision += 1
        return poses


class Frame(NamedTuple):
    rgb: np.ndarray
    depth: np.ndarray
    instance: np.ndarray
    normal: np.ndarray


class CameraBatch:
    """Snapshot of ordered pinhole calibrations. Reusable across poses and lighting changes."""

    def __init__(self, width, height, cameras):
        self._size = (width, height)
        # The shader uses 60 floats. Each uniform starts at a 256-byte boundary.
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


class WorldBatch:
    """Independent scenes sharing mesh storage, with live poses and lighting."""

    def __init__(self, scenes):
        self.scenes = tuple(scenes)
        if not self.scenes or not all(isinstance(s, Scene) and s._parts for s in self.scenes):
            raise ValueError("Expected one or more nonempty Scene objects")
        self._sizes = tuple(s._revision for s in self.scenes)
        self._draws = []
        self._offsets = [0]
        meshes = {}
        self._arrays = []
        self._dynamic = {}
        parts = []
        for scene in self.scenes:
            draws = []
            scene_arrays = {}
            for (mesh, start), poses in scene._arrays.items():
                scene_arrays.setdefault(mesh, []).append((start, poses))
            for mesh, group in scene._parts.items():
                if isinstance(mesh, DynamicMesh):
                    index = meshes.setdefault((mesh, None, None), len(meshes))
                    self._dynamic[index] = mesh
                else:
                    index = meshes.setdefault(
                        (mesh._data, mesh._surface, mesh._coarse), len(meshes)
                    )
                for start, poses in scene_arrays.get(mesh, ()):
                    self._arrays.append((len(parts) + start, poses))
                draws.append((index, len(group)))
                parts.extend(group)
            self._draws.append(draws)
            self._offsets.append(len(parts))
        self._vertices = tuple(
            v if isinstance(v, DynamicMesh) else v + (coarse or b"") for v, _, coarse in meshes
        )
        self._layout = tuple(meshes)
        self._prepare_meshes()
        self._poses = [part[0] for part in parts]
        self._rows = np.empty((len(parts), 24), dtype="<f4")
        self._rows[:, 16:] = [part[1] for part in parts]

    def _prepare_meshes(self):
        meshes = self._layout
        self._counts = []
        maps = {}
        uv = []
        textured = any(surface is not None for _, surface, _ in meshes)
        for data, surface, coarse in meshes:
            n = len(data._data if isinstance(data, DynamicMesh) else data) // 24
            index = 0
            if textured:
                coords, images = (
                    surface if surface is not None else (bytes(n * 8), (_WHITE, _WHITE))
                )
                uv.append(coords + bytes(len(coarse or b"") // 3))
                index = maps.setdefault(images, len(maps))
            self._counts.append((n, index, len(coarse or b"") // 24))
        self._uv = b"".join(uv)
        self._maps = list(maps)

    def __len__(self):
        return len(self.scenes)

    def transforms(self):
        """Snapshot of flat world, mesh, instance order. Pass a modified copy to render_worlds."""
        if not self._arrays:
            return np.asarray(self._poses, dtype="<f4")
        result = np.empty((len(self._poses), 4, 4), dtype="<f4")
        i = 0
        for start, group in self._arrays:
            if start > i:
                result[i:start] = self._poses[i:start]
            i = start + len(group)
            result[start:i] = group
        if i < len(result):
            result[i:] = self._poses[i:]
        return result

    def _validate(self):
        if any(s._revision != n for s, n in zip(self.scenes, self._sizes, strict=True)):
            raise ValueError("Scene geometry changed. Call prepare_worlds again")

    def placement_indices(self, *, world=None, instances=None):
        """Flat placement rows in scene order, optionally restricted by world or instance ID."""
        self._validate()
        start, stop = 0, len(self._rows)
        if world is not None:
            if type(world) is not int or not 0 <= world < len(self):
                raise ValueError("Unknown world index")
            start, stop = self._offsets[world : world + 2]
        if instances is None:
            return np.arange(start, stop)
        return start + np.flatnonzero(np.isin(self._rows[start:stop, 19], instances))

    def pose_buffer(self):
        """Snapshot all poses once. Use buffer[indices] = matrices to move selected parts."""
        self._validate()
        return PoseBuffer(self)

    def _update(self, transforms):
        self._validate()
        poses = self.transforms() if transforms is None else np.asarray(transforms, dtype="<f4")
        if poses.shape != (len(self._poses), 4, 4):
            raise ValueError("Expected one 4x4 transform per mesh placement")
        self._rows[:, :16].reshape(-1, 4, 4)[:] = poses.transpose(0, 2, 1)
        if not np.isfinite(self._rows).all():
            raise ValueError("Nonfinite scene")


class PoseBuffer:
    """Editable placement snapshot in GPU layout. Edits replace whole 4x4 matrices."""

    def __init__(self, worlds):
        self._worlds = worlds
        self._rows = worlds._rows.copy()
        self._poses = self._rows[:, :16].reshape(-1, 4, 4).transpose(0, 2, 1)
        self._poses[:] = worlds.transforms()
        if not np.isfinite(self._rows).all():
            raise ValueError("Nonfinite scene")
        self._dirty = np.zeros(len(self._rows), dtype=bool)
        self._revision = 0
        self._flushed = 0

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        return self._poses[index].copy()

    def __setitem__(self, index, value):
        if isinstance(index, tuple):
            raise TypeError("Select complete placements with a slice or array")
        matrices = np.asarray(value, dtype="<f4")
        if matrices.shape[-2:] != (4, 4) or not np.isfinite(matrices).all():
            raise ValueError("Expected finite 4x4 transforms")
        self._poses[index] = matrices
        self._dirty[index] = True
        self._revision += 1

    def _sync(self, renderer):
        # A second renderer might have consumed an earlier edit. Fall back to a
        # full upload if the device snapshot predates the remaining dirty rows.
        if renderer._resident == (self, self._revision):
            return
        if renderer._resident == (self, self._flushed) and self._dirty.sum() < len(self) / 4:
            indices = np.flatnonzero(self._dirty)
            if len(indices):
                renderer._gpu.write_placements(indices.tolist(), self._rows[indices].tobytes())
        else:
            renderer._gpu.write_placements([], self._rows.tobytes())
        self._dirty.fill(False)
        self._flushed = self._revision
        renderer._resident = (self, self._revision)


class Renderer:
    """GPU resources stay allocated across calls. Use one renderer per rendering thread."""

    def __init__(
        self,
        width=640,
        height=480,
        *,
        shadow_size=1024,
        quality="studio",
        device="auto",
        culling=False,
        lod_pixels=0,
    ):
        if quality not in ("training", "studio"):
            raise ValueError("Expected quality 'training' or 'studio'")
        self._training = quality == "training"
        if device not in ("auto", "cuda"):
            raise ValueError("Expected device 'auto' or 'cuda'")
        if not 0 <= lod_pixels < np.inf:
            raise ValueError("Expected a nonnegative LOD threshold")
        self._lod_pixels = lod_pixels
        self._gpu = Engine(
            width,
            height,
            64 if self._training else shadow_size,
            self._training,
            device == "cuda",
            bool(culling or lod_pixels),
        )
        self._cuda = None
        if device == "cuda":
            from .cuda import CudaOutput

            self._cuda = CudaOutput(self._gpu, width, height)
        self.width, self.height = width, height
        self.adapter = self._gpu.adapter
        self._active = None
        self._resident = None
        self._capture_id = 0

    @property
    def max_batch_size(self):
        """Hardware submission size. Larger requests are automatically split."""
        return self._gpu.max_batch_size

    def prepare_cameras(self, cameras):
        """Cache ordered cameras at this resolution. Large groups can span submissions."""
        if isinstance(cameras, CameraBatch):
            if cameras._size != (self.width, self.height):
                raise ValueError("Camera batch resolution differs from renderer")
            batch = cameras
        else:
            batch = CameraBatch(self.width, self.height, tuple(cameras))
        if not len(batch):
            raise ValueError("Expected at least one camera")
        return batch

    def prepare_worlds(self, scenes):
        """Cache geometry and materials, retaining references to live scene poses."""
        return WorldBatch(scenes)

    def _activate(self, worlds):
        if isinstance(worlds, Scene):
            if (
                self._active is None
                or len(self._active) != 1
                or self._active.scenes[0] is not worlds
                or worlds._revision != self._active._sizes[0]
            ):
                worlds = self.prepare_worlds([worlds])
            else:
                worlds = self._active
        if not isinstance(worlds, WorldBatch):
            raise TypeError("Expected a Scene or prepared WorldBatch")
        if any(len(mesh._data) != worlds._counts[i][0] * 24 for i, mesh in worlds._dynamic.items()):
            worlds._prepare_meshes()
        if self._active is not worlds or self._active_counts is not worlds._counts:
            self._resident = None
            self._gpu.upload(
                b"".join(v._data if isinstance(v, DynamicMesh) else v for v in worlds._vertices),
                worlds._counts,
                worlds._uv,
                worlds._maps,
                worlds._draws,
            )
            self._active = worlds
            self._active_counts = worlds._counts
            self._versions = {i: mesh.version for i, mesh in worlds._dynamic.items()}
        else:
            for i, mesh in worlds._dynamic.items():
                if mesh.version != self._versions[i]:
                    self._gpu.update_mesh(i, mesh._data)
                    self._versions[i] = mesh.version
        return worlds

    def _inputs(self, source, cameras, transforms, *, tensor=False, chunk_size=None):
        limit = self.max_batch_size if chunk_size is None else chunk_size
        if type(limit) is not int or not 1 <= limit <= self.max_batch_size:
            raise ValueError(f"Expected chunk_size from 1 to {self.max_batch_size}")
        self._capture_id += 1
        capture = self._capture_id
        worlds = self._activate(source)
        cameras = self.prepare_cameras([cameras] if isinstance(cameras, Camera) else cameras)
        if len(worlds) > 1 and len(cameras) not in (1, len(worlds)):
            raise ValueError("Expected one shared camera or one camera per world")
        count = max(len(worlds), len(cameras))
        uniforms = np.broadcast_to(cameras._rows, (count, 64)).copy()
        uniforms[:, 62:64] = [self._lod_pixels, self.height]
        last = None
        for i, scene in enumerate(worlds.scenes):
            light = scene.light
            if light is not last:
                lighting = (light.matrix().T.ravel(), unit(light.direction), light.environment())
                last = light
            row = uniforms[i] if len(worlds) > 1 else uniforms
            row[..., 16:32] = lighting[0]
            row[..., 39] = 0 if self._training else light.radius
            row[..., 40:43] = lighting[1]
            row[..., 43] = light.intensity
            row[..., 44:60] = lighting[2]
        if not np.isfinite(uniforms).all():
            raise ValueError("Nonfinite light")
        device_poses = tensor and getattr(transforms, "is_cuda", False)
        resident = isinstance(transforms, PoseBuffer)
        if not resident:
            self._resident = None
        if resident:
            worlds._validate()
            if transforms._worlds is not worlds:
                raise ValueError("Pose buffer belongs to another WorldBatch")
            transforms._sync(self)
        elif device_poses:
            worlds._validate()
            self._cuda.prepare(worlds, transforms)
        else:
            worlds._update(transforms)
        start = 0
        while start < count:
            if capture != self._capture_id:
                raise RuntimeError("A different capture interrupted the world stream")
            stop = min(count, start + limit)
            if device_poses and len(worlds) > 1:
                # Respect the shared Vulkan/CUDA buffer with heterogeneous placement counts.
                from bisect import bisect_right

                max_row = worlds._offsets[start] + self._cuda.capacity // worlds._rows.strides[0]
                stop = bisect_right(worlds._offsets, max_row, start, stop + 1) - 1
                if stop == start:
                    raise ValueError("One world's transforms exceed the CUDA transfer buffer")
            a, b = (start, stop) if len(worlds) > 1 else (0, 1)
            lo, hi = worlds._offsets[a], worlds._offsets[b]
            if resident:
                rows = None
            elif device_poses:
                self._cuda.upload(lo, hi)
                rows = b""
            else:
                rows = worlds._rows[lo:hi].tobytes()
            yield count, start, stop, uniforms[start:stop].tobytes(), rows, a
            start = stop

    def _capture(self, source, cameras, full, transforms=None):
        output = None
        for total, start, stop, uniforms, rows, first in self._inputs(source, cameras, transforms):
            data = self._gpu.render(uniforms, rows, full, first, False)
            chunk = self._decode(data, stop - start, full)
            if stop - start == total:
                return chunk if full else chunk[0]
            if output is None:
                output = [np.empty((total, *v.shape[1:]), v.dtype) for v in chunk]
            for dst, src in zip(output, chunk, strict=True):
                dst[start:stop] = src
        for array in output:
            array.setflags(write=False)
        return Frame(*output) if full else output[0]

    def _decode(self, data, n, full):
        color, scalar, packed_normals = data
        shape = (n, self.height, self.width)
        rgb = np.frombuffer(color, np.uint8).reshape(*shape, 3)
        if not full:
            return (rgb,)
        count = n * self.height * self.width
        depth = np.frombuffer(scalar, "<f4", count).reshape(shape)
        ids = np.frombuffer(scalar, "<u4", count, 4 * count).reshape(shape)
        normals = np.frombuffer(packed_normals, "<f4").reshape(*shape, 3)
        return Frame(rgb, depth, ids, normals)

    def render_tensor(self, source, cameras, *, transforms=None, rgb_only=False):
        """Render a Scene or WorldBatch directly to independent PyTorch CUDA tensors."""
        if self._cuda is None:
            raise RuntimeError("Create Renderer with device='cuda' for tensor output")
        full = not rgb_only
        for total, start, stop, uniforms, rows, first in self._inputs(
            source, cameras, transforms, tensor=True
        ):
            if start == 0:
                output = self._cuda.allocate(total, full)
            self._gpu.render(uniforms, rows, full, first, True)
            self._cuda.copy(output, start, stop, full)
        return output

    def iter_worlds(
        self, worlds, cameras, *, transforms=None, rgb_only=False, chunk_size=None, tensor=False
    ):
        """Stream (start index, frames) without allocating all images at once.

        Consume in order before starting another capture on this renderer.
        Geometry, lighting and poses are sampled once per stream.
        """
        if not isinstance(worlds, WorldBatch):
            raise TypeError("Call prepare_worlds first")
        if tensor and self._cuda is None:
            raise RuntimeError("Create Renderer with device='cuda' for tensor output")
        full = not rgb_only
        for _, start, stop, uniforms, rows, first in self._inputs(
            worlds, cameras, transforms, tensor=tensor, chunk_size=chunk_size
        ):
            n = stop - start
            if tensor:
                output = self._cuda.allocate(n, full)
                self._gpu.render(uniforms, rows, full, first, True)
                self._cuda.copy(output, 0, n, full)
            else:
                data = self._gpu.render(uniforms, rows, full, first, False)
                chunk = self._decode(data, n, full)
                output = chunk if full else chunk[0]
            yield start, output

    def render_worlds(self, worlds, cameras, *, transforms=None, rgb_only=False):
        """Capture independent worlds with one shared camera or one per world."""
        if not isinstance(worlds, WorldBatch):
            raise TypeError("Call prepare_worlds first")
        return self._capture(worlds, cameras, not rgb_only, transforms)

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
