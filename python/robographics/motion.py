"""Rigid and deforming surface bindings for procedural models and recorded simulator trajectories."""

from dataclasses import dataclass

import numpy as np

from .core import Camera, DynamicMesh, Light, Material, Mesh, Scene, pose
from .liquid import LiquidSurface
from .shapes import sphere


class BondSurface:
    """Visual connectors for a RoboPhysics bonded network. Node collisions remain separate."""

    def __init__(self, points, bonds, radius):
        self.bonds = np.array(bonds, copy=True)
        self.radius = radius
        if (
            self.bonds.ndim != 2
            or self.bonds.shape[1] != 2
            or not len(self.bonds)
            or self.bonds.dtype.kind not in "iu"
            or self.bonds.min() < 0
            or self.bonds.max() >= len(points)
            or not 0 < radius < np.inf
        ):
            raise ValueError("Expected node pairs and a positive connector radius")
        # Four sides per connector. The end caps are inside the node spheres.
        faces = [[j, (j + 1) % 4, j + 4] for j in range(4)] + [
            [(j + 1) % 4, (j + 1) % 4 + 4, j + 4] for j in range(4)
        ]
        faces = np.asarray(faces) + 8 * np.arange(len(bonds))[:, None, None]
        self.mesh = DynamicMesh(self._vertices(points), faces.reshape(-1, 3))

    def _vertices(self, points):
        p = np.asarray(points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) <= self.bonds.max():
            raise ValueError("Expected XYZ node positions")
        ends = p[self.bonds]
        d = ends[:, 1] - ends[:, 0]
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-15)
        u = np.cross(d, np.eye(3)[np.argmin(np.abs(d), axis=1)])
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-15)
        v = np.cross(d, u)
        ring = np.stack((u, v, -u, -v), axis=1) * self.radius
        return (ends[:, :, None, :] + ring[:, None, :, :]).reshape(-1, 3)

    def update(self, state):
        """Read one world observation, including permanent or restored bond failures."""
        live = np.asarray(state["material.intact"])
        if live.shape != (len(self.bonds),) or not np.isin(live, [0, 1]).all():
            raise ValueError("Expected the intact flag for each bond")
        self.mesh.update(
            self._vertices(state["material.position"]), intact=np.repeat(live.astype(bool), 8)
        )


class Rig:
    """A scene whose child parts follow named frames, each with a fixed local pose."""

    def __init__(self, camera: Camera, light: Light):
        self.scene = Scene(light)
        self.camera = camera
        self._groups = {}
        self._surfaces = {}
        self._particles = {}
        self.labels = {}

    def add(self, mesh, material, transform, *, instance, parent=None):
        part = self.scene.add(mesh, material, transform, instance=instance)
        if parent is not None:
            self._groups.setdefault(parent, []).append((part, part.copy()))
        return part

    def update(self, poses, vertices=None):
        """Apply absolute world matrices. Unbound parts stay fixed."""
        if self._surfaces or self._particles:
            if vertices is None:
                raise ValueError("This rig needs the recorded vertices for each frame")
            for name, mesh in self._surfaces.items():
                mesh.update(np.asarray(vertices[name]).reshape(-1, 3))
            for name, matrices in self._particles.items():
                xyz = np.asarray(vertices[name], dtype=float).reshape(-1, 3)
                if len(xyz) > len(matrices) or not np.isfinite(xyz).all():
                    raise ValueError("Invalid particle cloud or capacity exceeded")
                # Unused slots collapse to zero area in both color and shadow passes.
                active = matrices[: len(xyz)]
                active[:] = poses[name]
                active[:, :3, 3] += xyz @ poses[name][:3, :3].T
                matrices[len(xyz) :, :3, :] = 0
        for name, group in self._groups.items():
            T = poses[name]
            for part, local in group:
                np.matmul(T, local, out=part)


def _interpolate(a, b, u):
    """Shortest relative rotation, including a stable axis at a half turn."""
    result = a.copy()
    result[:3, 3] += u * (b[:3, 3] - a[:3, 3])
    relative = b[:3, :3] @ a[:3, :3].T
    angle = np.arccos(np.clip((np.trace(relative) - 1) * 0.5, -1, 1))
    if angle > 1.0e-9:
        skew = relative - relative.T
        axis = skew[[2, 0, 1], [1, 2, 0]]
        if np.pi - angle < 1.0e-5:
            _, vectors = np.linalg.eigh(relative + relative.T)
            v = vectors[:, -1]
            axis = v if v @ axis >= 0 else -v
        length = np.linalg.norm(axis)
        if length > 0:
            x, y, z = axis / length
            k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            s = u * angle
            result[:3, :3] = (np.eye(3) + np.sin(s) * k + (1 - np.cos(s)) * (k @ k)) @ a[:3, :3]
    return result


@dataclass
class Motion:
    hz: int
    frames: list
    vertices: list | None = None

    def apply(self, rig, index):
        rig.update(self.frames[index], None if self.vertices is None else self.vertices[index])
        if hasattr(rig, "sample_hardware"):
            rig.sample_hardware(index, 0)

    def sample(self, rig, seconds):
        """Interpolate between two recorded states, including moving triangle vertices."""
        if not np.isfinite(seconds) or seconds < 0 or seconds > (len(self.frames) - 1) / self.hz:
            raise ValueError("Time outside recorded motion")
        t = seconds * self.hz
        if abs(t - round(t)) < 1e-10:
            self.apply(rig, round(t))
            return self.frames[round(t)]
        i = int(t)
        u = t - i
        poses = {
            key: _interpolate(a, self.frames[i + 1][key], u) for key, a in self.frames[i].items()
        }
        xyz = {}
        if self.vertices is not None:
            for key, a in self.vertices[i].items():
                a, b = (
                    np.asarray(a, dtype=float),
                    np.asarray(self.vertices[i + 1][key], dtype=float),
                )
                # Emitted particles first appear at the recorded birth frame.
                n = min(a.size, b.size)
                xyz[key] = a.copy()
                xyz[key][:n] += u * (b[:n] - a[:n])
        rig.update(poses, xyz)
        if hasattr(rig, "sample_hardware"):
            rig.sample_hardware(i, u)
        return poses

    @classmethod
    def from_record(cls, run):
        """Consume a robophysics.viewer.record result without importing the simulator."""
        names = [run["aliases"].get(m["name"], m["name"]) for m in run["mesh"]]

        def matrix(row):
            value = np.asarray(row, dtype=float)
            return pose(value[:3], value[3:].reshape(3, 3))

        frames = [
            {k: matrix(row) for k, row in zip(names, f["poses"], strict=True)}
            for f in run["frames"]
        ]
        if len(set(names)) != len(names):
            raise ValueError("Ambiguous frame names in replay")
        vertices = [
            {names[int(i)]: v for i, v in f.get("vertices", {}).items()} for f in run["frames"]
        ]
        return cls(run["hz"], frames, vertices)


def collision_rig(run, camera, light=None, *, particle_sides=10, smooth_water=True):
    """Visualize generic RoboPhysics tasks using the recorded collision surfaces."""
    rig = Rig(camera, light or Light())
    _add_recorded(rig, run, particle_sides=particle_sides, smooth_water=smooth_water)
    return rig


def _add_recorded(rig, run, *, particle_sides=10, smooth_water=True, dynamic_only=False):
    """Reuse recorded surfaces and the same one-based identifiers in either view."""
    colors = [(47, 162, 163), (221, 135, 54), (94, 124, 178), (165, 170, 183)]
    for i, m in enumerate(run["mesh"]):
        p = np.asarray(m["xyz"]).reshape(-1, 3)
        name = run["aliases"].get(m["name"], m["name"])
        rig.labels[name] = i + 1
        if dynamic_only and str(i) not in run["frames"][0].get("vertices", {}):
            continue
        color = tuple(bytes.fromhex(m["color"][1:])) if "color" in m else colors[i % len(colors)]
        material = Material(color, 0.17 if name == "Water" else 0.52)
        if dynamic_only and name == "Fabric":
            material = Material(color, 0.82, finish="fabric")
        if dynamic_only and name == "Water":
            material = Material((47, 139, 171), 0.16, 0.17)
        f = np.asarray(m["faces"]).reshape(-1, 3)
        key = str(i)
        if m.get("radius", 0) > 0 and not len(f):
            if name == "Water" and smooth_water:
                distances = np.linalg.norm(p[1:] - p[0], axis=1) if len(p) else np.empty(0)
                spacing = distances[distances > 0].min() if np.any(distances > 0) else m["radius"]
                mesh = LiquidSurface(p, spacing)
                rig._surfaces[name] = mesh
                rig.add(mesh, material, pose(), instance=i + 1, parent=name)
                continue
            capacity = max(len(frame["vertices"][key]) // 3 for frame in run["frames"])
            mesh = sphere(m["radius"], sides=particle_sides)
            rig._particles[name] = rig.scene.add_instances(
                mesh, max(1, capacity), material, instance=i + 1
            )
            continue
        if key in run["frames"][0].get("vertices", {}):
            mesh = DynamicMesh(p, f)
            rig._surfaces[name] = mesh
            rig.add(mesh, material, pose(), instance=i + 1, parent=name)
            continue
        if not len(f):
            raise ValueError("Expected a triangle surface or particle radius")
        a, b, c = p[f].transpose(1, 0, 2)
        # Poles of a revolved collision shape can have repeated vertices.
        valid = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0
        rig.add(
            Mesh(p, f[valid]),
            material,
            pose(),
            instance=i + 1,
            parent=name,
        )
    if rig._particles or rig._surfaces:
        Motion.from_record({**run, "frames": run["frames"][:1]}).apply(rig, 0)
