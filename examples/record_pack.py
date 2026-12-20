"""Run eight independent RoboAssets inspection dogs and package the native motion for Studio."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import roboassets as ra
from roboassets import robots
from robographics.core import _FINISH
from robophysics.urdf import load_urdf
from robophysics.world import World
from robophysics.world_batch import WorldBatch

DT = 0.001
STRIDE = 40
AMPLITUDE = np.linspace(0.030, 0.050, 8)
FEET = ("front_left", "front_right", "rear_left", "rear_right")


def model(rig):
    # Use one inscribed sphere per foot. Retain the complete inertial tree.
    xml = ET.fromstring(rig.urdf())
    for link in xml.findall("link"):
        for collision in link.findall("collision"):
            if not collision.get("name").endswith("_foot"):
                link.remove(collision)
            else:
                shape = collision.find("geometry")
                shape.clear()
                ET.SubElement(shape, "sphere", radius="0.019")
    robot = load_urdf(xml, base_speed=(4.0, 10.0))
    expected = tuple(f"{leg}_{joint}" for leg in FEET for joint in ("roll", "hip", "knee"))
    if robot.joint_names[6:] != expected or len(robot.spheres) != 4:
        raise ValueError("Expected the 12-axis inspection dog with four foot contacts")
    return robot


def target(t, amplitude):
    """Sagittal two-link IK for alternating diagonals, in the asset's neutral frame."""
    k = np.array([-1, -1, 1, 1])
    phase = t * np.pi * 3 + np.array([0, np.pi, np.pi, 0])
    amp = amplitude[:, None]
    ramp = np.clip(t * 4, 0, 1)
    dy = amp * np.sin(phase) * ramp
    h = 0.409 - np.minimum(amp, 0.032) * np.maximum(0, -np.cos(phase)) * ramp
    a = np.hypot(0.105, 0.19)
    b = np.hypot(0.105, 0.219)
    d = k * np.arccos((h * h + dy * dy - a * a - b * b) / (2 * a * b))
    hip = (
        np.arctan2(dy, h)
        - np.arctan2(b * np.sin(d), a + b * np.cos(d))
        - np.arctan2(-k * 0.105, 0.19)
    )
    knee = d - np.arctan2(k * 0.105, 0.219) + np.arctan2(-k * 0.105, 0.19)
    return np.stack((hip * 0, hip, knee), axis=-1).reshape(len(amp), 12)


def record(rig):
    robot = model(rig)
    n = len(AMPLITUDE)
    world = World(
        dt=DT, floor=0.0, floor_friction=1, iterations=8, **robot.world_options(free_root=True)
    )
    batch = WorldBatch(world, n)
    s = batch.reset()
    frames = []
    names = robot.joint_names[6:]
    last = target(0, AMPLITUDE)
    for i in range(2001):
        if i % STRIDE == 0:
            poses = []
            state = []
            for lane in range(n):
                q = s["arm.q"][lane]
                root = np.eye(4)
                root[:3, :3] = s["arm.base_rotation"][lane]
                root[:3, 3] = q[:3]
                state.extend([*q[:3], root[2, 2], *q[6:]])
                # The grid offset is for display only. No force crosses lane boundaries.
                root[:3, 3] += [(lane % 4 - 1.5) * 1.15, (lane // 4 - 0.5) * 1.55, 0]
                transforms = rig.transforms(dict(zip(names, q[6:], strict=True)))
                for key in ("base", *names):
                    matrix = root @ transforms[key]
                    poses.append(np.r_[matrix[:3, 3], matrix[:3, :3].ravel()].tolist())
            frames.append(
                {
                    "time": i * DT,
                    "state": state,
                    "poses": poses,
                    "action": AMPLITUDE.tolist() if i else None,
                    "reward": float(-s["arm.q"][:, 1].mean()),
                    "success": None,
                }
            )
        if i == 2000:
            break
        goal = target(i * DT, AMPLITUDE)
        torque = 180 * (goal - s["arm.q"][:, 6:]) + 1.4 * ((goal - last) / DT - s["arm.v"][:, 6:])
        last = goal
        action = np.clip(torque, -robot.effort[6:], robot.effort[6:])
        s = batch.step({"arm.effort": np.column_stack((np.zeros((n, 6)), action))})
    print("Forward displacement (m)", -s["arm.q"][:, 1])
    return {
        "task": "quadruped-stride",
        "instruction": "Trot forward using a different stride amplitude in each lane.",
        "hz": 25,
        "seed": 0,
        "mesh": [{"name": f"{i}.{link}"} for i in range(n) for link in ("base", *names)],
        "aliases": {},
        "names": [f"{i}.{k}" for i in range(n) for k in ("x", "y", "z", "upright", *names)],
        "actions": [f"stride {i + 1}" for i in range(n)],
        "units": ["m"] * n,
        "low": [0] * n,
        "high": [0.05] * n,
        "frames": frames,
        "gait": {
            "physics_hz": 1000,
            "control": "stride amplitude in metres, 1.5 Hz diagonal gait, 1 kHz joint PD",
            "reward": "mean forward displacement in metres",
            "independent_worlds": n,
            "collision": "one 19 mm sphere per foot and flat ground",
        },
    }


def build(path):
    rig = robots.load_robot("robot_dog")
    run = record(rig)
    view = ra.Visuals([ra.Place("dog", rig.asset)], label_resolution=0)
    lookup = {
        id(t): (mesh, paint) for mesh, parts in view.scene._parts.items() for t, paint in parts
    }
    owners = {name: j.name for j in rig.joints for name in j.members}
    meshes = {}
    pieces = []
    for (_, part), members in view._members.items():
        for live, local in members:
            mesh, p = lookup[id(live)]
            idx = meshes.setdefault(mesh._data, len(meshes))
            rgb = np.rint(np.array(p[:3]) ** (1 / 2.2) * 255).astype(int).tolist()
            pieces.append(
                [
                    owners.get(part, "base"),
                    idx,
                    [rgb, p[4], p[5], _FINISH[int(p[6])], p[7]],
                    local.tolist(),
                ]
            )
    with ZipFile(path, "w") as out:
        for i, data in enumerate([run, {"pieces": pieces}]):
            out.writestr(
                ZipInfo(("pack.json", "dog.json")[i]),
                json.dumps(data, separators=(",", ":"), allow_nan=False),
                compress_type=ZIP_DEFLATED,
            )
        for data, i in meshes.items():
            out.writestr(ZipInfo(f"{i}.mesh"), data, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[1] / "python/robographics/data/pack.zip")
