"""Rigid-frame bindings for procedural models and recorded simulator trajectories."""

from dataclasses import dataclass

import numpy as np

from .core import Camera, Light, Material, Mesh, Scene, pose


class Rig:
    """A scene whose child parts follow named frames, each with a fixed local pose."""

    def __init__(self, camera: Camera, light: Light):
        self.scene = Scene(light)
        self.camera = camera
        self._groups = {}

    def add(self, mesh, material, transform, *, instance, parent=None):
        part = self.scene.add(mesh, material, transform, instance=instance)
        if parent is not None:
            self._groups.setdefault(parent, []).append((part, part.copy()))
        return part

    def update(self, poses):
        """Apply absolute world matrices. Unbound parts stay fixed."""
        for name, group in self._groups.items():
            T = poses[name]
            for part, local in group:
                np.matmul(T, local, out=part)


@dataclass
class Motion:
    hz: int
    frames: list

    def apply(self, rig, index):
        rig.update(self.frames[index])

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
        return cls(run["hz"], frames)


def collision_rig(run, camera, light=None):
    """Visualize generic RoboPhysics tasks using the recorded collision surfaces."""
    rig = Rig(camera, light or Light())
    colors = [(47, 162, 163), (221, 135, 54), (94, 124, 178), (165, 170, 183)]
    for i, m in enumerate(run["mesh"]):
        p = np.asarray(m["xyz"]).reshape(-1, 3)
        f = np.asarray(m["faces"]).reshape(-1, 3)
        a, b, c = p[f].transpose(1, 0, 2)
        # Poles of a revolved collision shape can have repeated vertices.
        valid = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0
        name = run["aliases"].get(m["name"], m["name"])
        rig.add(
            Mesh(p, f[valid]),
            Material(colors[i % len(colors)]),
            pose(),
            instance=i + 1,
            parent=name,
        )
    return rig
