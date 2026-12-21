"""RoboAssets display assemblies for compatible RoboPhysics recordings."""

import hashlib
import json
from functools import lru_cache
from importlib.resources import files
from zipfile import ZipFile

import numpy as np

from .core import Camera, Light, Material, Mesh, pose
from .motion import Rig
from .photography import GLASS, WATER
from .shapes import box


def signature(run):
    """Identify compatible link ordering, topology, units and signal layout."""
    layout = [run.get(key) for key in ("example", "mesh", "aliases", "names", "units")]
    layout.append(sorted(run["frames"][0].get("vertices", {})))
    return hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()


def _read(name):
    path = files("robographics").joinpath("data/laboratory.zip")
    with path.open("rb") as stream, ZipFile(stream) as archive:
        return archive.read(name)


@lru_cache(maxsize=1)
def catalog():
    return json.loads(_read("catalog.json"))


def compatible(run):
    entry = catalog().get(run.get("example"))
    return entry is not None and entry["signature"] == signature(run)


def _camera(meta, bounds):
    # Fit both modes to the same swept box, including the external hardware.
    center, half = np.asarray(meta["center"]), np.asarray(meta["half"])
    lo = np.minimum(center - half, bounds[0])
    hi = np.maximum(center + half, bounds[1])
    center, half = (lo + hi) / 2, (hi - lo) / 2
    a, b = meta["yaw"], meta["pitch"]
    right = np.array([-np.sin(a), np.cos(a), 0])
    eye = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    up = np.cross(eye, right)
    span = np.linalg.norm(half) * 2
    corners = (np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1) * half
    extent = np.maximum(np.abs(corners @ right) / 1.6, np.abs(corners @ up))
    distance = np.max(corners @ eye + 1.12 * extent / np.tan(np.deg2rad(13)))
    camera = Camera(
        tuple(center + eye * distance), tuple(center), fovy=26, near=span * 0.002, far=span * 24
    )
    light = Light(
        target=tuple(center),
        radius=span * 0.89,
        softness=1.5,
        fill=(0.23, 0.25, 0.29),
        reflection=1.18,
        rotation=0.55,
    )
    return camera, light, span, lo[2]


def _paint(p):
    pattern = p["material"]
    if pattern == 6:
        # Screen-door coverage shares a visibility decision across the sensor channels.
        return Material((185, 226, 236), 0.13, opacity=0.042)
    if p.get("signal") in ("volume_ml", "supply_ml"):
        return Material((48, 150, 177), 0.14)
    finish = {2: "oak_cross", 3: "oak", 4: "brushed", 5: "rubber"}.get(pattern, "plain")
    return Material(tuple(p["color"]), max(0.05, p["roughness"]), p["metal"], finish)


class LaboratoryRig(Rig):
    """Hardware follows its parent link after each absolute pose update."""

    def __init__(self, camera, light, run):
        super().__init__(camera, light)
        self.recording = run
        self.hardware = []
        self.untracked = set()

    def sample_hardware(self, i, u):
        # Poses and motion vertices are interpolated by Motion.sample. Apply the
        # same shutter time to the remaining control signals.
        frames = self.recording["frames"]
        for matrix, p, index, lit in self.hardware:
            if p["id"] < 0:
                matrix[:] = np.eye(4)
            signal = p.get("motion") or p["signal"]
            value = 0
            if index is not None:
                value = frames[i]["state"][index]
                if u:
                    value += u * (frames[i + 1]["state"][index] - value)
            if signal == "rod":
                matrix[0, 0] = 1 + matrix[0, 3] / (2 * p["half"][0])
            elif signal == "piston":
                matrix[2, 2] += matrix[2, 3] / (2 * p["half"][2])
                matrix[2, 3] = 0
            elif signal == "landing_pad":
                depth = np.clip(0.025 - value, 0, 0.012)
                matrix[2, 2] = 1 - depth / 0.012
                matrix[2, 3] = -depth
            elif signal == "plungeRod":
                matrix[2, 2] = (0.256 - matrix[2, 3]) / 0.1
            elif signal == "stirCrank":
                x, y = matrix[:2, 3] - 0.112
                r = np.hypot(x, y)
                if r:
                    matrix[:2, :2] = [[x / r, -y / r], [y / r, x / r]]
            elif signal in ("volume_ml", "supply_ml"):
                scale = np.clip(0.2 * value, 0, 60)
                height = p["mid"][2]
                matrix[:3, 3] += matrix[:3, 2] * (height + (0.0005 - height) * scale)
                matrix[:3, 2] *= scale
                if not scale:
                    matrix[:3] = 0
            elif lit != (value > 0):
                # Collapse the inactive lamp. Finish overrides and domain variants
                # still share the same transforms, even in a copied Scene.
                matrix[:3] = 0


def build(run, bounds, *, detailed=True):
    """Return a matched laboratory or collision rig for a verified catalog layout."""
    from .motion import _add_recorded, collision_rig

    raw = _read(run["example"] + ".lab")
    header, data = raw.split(b"\n", 1)
    meta = json.loads(header)
    camera, light, span, floor = _camera(meta, bounds)
    if not detailed:
        return collision_rig(run, camera, light, smooth_water=False)
    rig = LaboratoryRig(camera, light, run)
    _add_recorded(rig, run, dynamic_only=True)
    names = [run["aliases"].get(m["name"], m["name"]) for m in run["mesh"]]
    vertices = np.frombuffer(data, dtype="<f4").reshape(-1, 6)
    start = 0
    for p in meta["parts"]:
        count = p["count"]
        values = vertices[start : start + count]
        start += count
        # Studio uses two-sided strips. Cycles needs outward winding at both
        # interfaces or the refracted ray can stay inside the tank wall.
        faces = np.arange(count).reshape(-1, 3)
        corners = values.reshape(-1, 3, 6)
        a, b, c = corners[:, :, :3].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        flip = (normal * corners[:, :, 3:].mean(1)).sum(1) < 0
        faces[flip] = faces[flip, ::-1]
        mesh = Mesh(values[:, :3], faces, values[:, 3:])
        if p["material"] == 6:
            mesh.optics = GLASS
        elif p.get("signal") in ("volume_ml", "supply_ml"):
            mesh.optics = WATER
        parent = names[p["id"]] if p["id"] >= 0 else None
        signal = p.get("motion") or p.get("signal")
        indicator = signal in ("pressed", "vacuum_Pa", "heat_W")
        ident = p["id"] + 1
        if signal and not indicator:
            # A scaled part does not have the rigid optical flow of its carrier.
            ident = rig.labels.setdefault("hardware." + signal, len(rig.labels) + 1)
            rig.untracked.add(ident)
        elif parent is None:
            ident = rig.labels.setdefault("fixture.hardware", len(rig.labels) + 1)
        part = rig.add(mesh, _paint(p), pose(), instance=ident, parent=parent)
        if signal:
            index = None
            if signal == "landing_pad":
                index = 0
            elif signal in run["names"]:
                index = run["names"].index(signal)
            rig.hardware.append((part, p, index, False))
            if indicator:
                color = (252, 100, 38) if signal == "heat_W" else (66, 222, 154)
                on = rig.add(mesh, Material(color, 0.22), pose(), instance=ident, parent=parent)
                rig.hardware.append((on, p, index, True))
    if start != len(vertices):
        raise ValueError("Laboratory mesh length mismatch")
    # The table is visual context only. Keep it distinct from contact geometry.
    table = rig.labels["optical bench"] = len(rig.labels) + 1
    x, y, _ = camera.target
    rig.add(
        box((span * 18, span * 18, span * 0.05)),
        Material((116, 123, 130), 0.52, 0.45, "brushed"),
        pose((x, y, floor - span * 0.026)),
        instance=table,
    )
    pitch = 0.05 if span < 0.85 else 0.1 if span < 1.7 else 0.2
    sockets = _sockets(pitch, min(21, int(np.ceil(1.5 * span / pitch))))
    rig.add(
        sockets,
        Material((43, 49, 54), 0.37, 0.4, "brushed"),
        pose((x, y, floor - span * 0.001)),
        instance=table,
    )
    return rig


@lru_cache(maxsize=8)
def _sockets(pitch, n):
    """One mesh for the countersunk socket rims across the optical table."""
    xy = (np.indices((2 * n + 1, 2 * n + 1)).reshape(2, -1).T - n) * pitch
    angle = np.arange(12) * np.pi / 6
    circle = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    radius = 0.058 * pitch
    rings = np.array([[0, 0.01], [0.86, 0.02], [1, 0.11], [1.24, 0.01]]) * radius
    p = np.zeros((len(xy), 4, 12, 3))
    p[..., :2] = xy[:, None, None, :] + rings[:, None, :1] * circle
    p[..., 2] = rings[:, None, 1]
    faces = []
    for j in range(12):
        k = (j + 1) % 12
        faces.append([0, 12 + j, 12 + k])
        for base in (12, 24):
            faces.extend(
                [[base + j, base + 12 + j, base + k], [base + k, base + 12 + j, base + 12 + k]]
            )
    f = np.array(faces) + 48 * np.arange(len(xy))[:, None, None]
    return Mesh(p.reshape(-1, 3), f.reshape(-1, 3))
