"""Build the cooperative lift and stair gallery from native RoboPhysics runs."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from roboassets import robots
from robophysics.viewer import record


def effort_limits(rig, names):
    xml = ElementTree.fromstring(rig.urdf())
    return np.array(
        [float(xml.find(f"joint[@name=\x27{k}\x27]/limit").get("effort")) for k in names]
    )


def staircase(path):
    rig = robots.load_robot("robot_dog")
    with np.load(path, allow_pickle=False) as data:
        if (
            str(data["terrain"]) != "stairs"
            or not bool(data["feedback"])
            or float(data["dt"]) != 0.001
            or len(data["states"]) != 5001
            or not np.isclose(data["push_Ns"][750], 1.5)
        ):
            raise ValueError(
                "Use the 5 second stairs run with the default push and feedback enabled"
            )
        names = data["joints"][6:].tolist()
        effort = data["effort"]
        loads = data["foot_normal_N"]
        stride = 40
        frames = []
        for i, s in enumerate(data["states"]):
            if i % stride:
                continue
            root = np.eye(4)
            root[:3, :3] = s[36:].reshape(3, 3)
            root[:3, 3] = s[:3]
            transforms = rig.transforms(dict(zip(names, s[6:18], strict=True)))
            poses = []
            for key in ["base", *names]:
                m = root @ transforms[key]
                poses.append(np.r_[m[:3, 3], m[:3, :3].ravel()].tolist())
            interval = slice(i - stride, i)
            frame = {
                "time": i * 0.001,
                "poses": poses,
                "state": [
                    *s[:3],
                    s[-1],
                    *s[6:18],
                    *(loads[interval].mean(0) if i else np.zeros(4)),
                ],
                "action": effort[interval].ravel().tolist() if i else None,
                "reward": -s[1],
                "success": None,
            }
            frames.append(frame)
        return {
            "task": "quadruped-stairs",
            "instruction": "Walk toward the steps and stay upright through a lateral push.",
            "hz": 25,
            "seed": int(data["seed"]),
            "aliases": {},
            "mesh": [{"name": k} for k in ["base", *names]],
            "names": [
                "x",
                "y",
                "z",
                "upright",
                *names,
                *[k + " mean N" for k in data["feet"].tolist()],
            ],
            "actions": [f"{k}[{j}]" for j in range(stride) for k in names],
            "units": ["N m"] * (stride * 12),
            "low": (-effort_limits(rig, names)).tolist() * stride,
            "high": effort_limits(rig, names).tolist() * stride,
            "frames": frames,
            "gait": {
                "physics_hz": 1000,
                "independent_worlds": 1,
                "forward_m": frames[-1]["reward"],
                "min_upright": float(data["states"][:, -1].min()),
                "push_Ns": 1.5,
            },
            "telemetry": {
                "physics_hz": 1000,
                "riser_m": 0.012,
                "tread_m": 0.18,
                "control": "40 consecutive 1 kHz torque commands in joint order per image interval",
                "foot_normal_N": loads.tolist(),
                "push_Ns": data["push_Ns"].tolist(),
                "joints": names,
            },
        }


def push(path, mode):
    rig = robots.load_robot("robot_dog")
    with np.load(path, allow_pickle=False) as d:
        if str(d["walk"]) != mode or len(d["states"]) != 3001 or float(d["dt"]) != 0.001:
            raise ValueError("Use the 3 s team_push recordings in both and left order")
        names = d["joints"][6:].tolist()
        frames = []
        effort = d["effort"].reshape(-1, 24)
        forces = d["crate_forces_N"]
        rotations = d["base_frames"]
        mounts = d["mounts"]
        states = d["states"]
        actors = ("left", "right")
        control = [k + "." + j for k in actors for j in names]
        bodies = [k + "." + j for k in actors for j in ["base", *names]]
        for i in range(0, len(states), 40):
            s = states[i]
            poses = []
            for lane, q in enumerate(s[:36].reshape(2, 18)):
                root = np.eye(4)
                root[:3, :3] = rotations[i, lane]
                root[:3, 3] = mounts[lane] + q[:3]
                transforms = rig.transforms(dict(zip(names, q[6:], strict=True)))
                for key in ["base", *names]:
                    m = root @ transforms[key]
                    poses.append(np.r_[m[:3, 3], m[:3, :3].ravel()].tolist())
            poses.append(s[72:].tolist())
            yaw = float(np.arctan2(s[78], s[75]))
            progress = float(states[0, 73] - s[73])
            load = -forces[i - 40 : i, :, 1].mean(0) if i else np.zeros(2)
            frames.append(
                {
                    "time": i * 0.001,
                    "state": [progress, yaw, *load, *s[6:18], *s[24:36]],
                    "poses": poses,
                    "action": effort[i - 40 : i].ravel().tolist() if i else None,
                    "reward": progress - 0.2 * abs(yaw),
                    "success": bool(progress >= 0.30 and abs(yaw) <= np.deg2rad(10)),
                }
            )
        return {
            "task": "shared-push",
            "instruction": "Push the crate forward at least 30 cm and keep its yaw within 10 degrees.",
            "hz": 25,
            "seed": 0,
            "aliases": {},
            "mesh": [{"name": k} for k in [*bodies, "crate"]],
            "frames": frames,
            "names": ["travel_m", "yaw_rad", "left_N", "right_N", *control],
            "actions": [f"{k}[{i}]" for i in range(40) for k in control],
            "units": ["N m"] * 960,
            "low": (-effort_limits(rig, names)).tolist() * 80,
            "high": effort_limits(rig, names).tolist() * 80,
            "gait": {
                "physics_hz": 1000,
                "independent_worlds": 1,
                "push_mode": mode,
                "travel": progress,
                "yaw": np.rad2deg(yaw),
                "impulse": (-forces[:, :, 1].sum(0) * 0.001).tolist(),
            },
            "telemetry": {
                "physics_hz": 1000,
                "joints": control,
                "mode": mode,
                "crate_forces_N": forces.tolist(),
                "reward": "forward metres minus 0.2 times absolute yaw in radians",
                "command": "40 time steps of left then right joint torques",
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stairs_npz", type=Path)
    parser.add_argument("both_npz", type=Path)
    parser.add_argument("left_npz", type=Path)
    args = parser.parse_args()
    entries = {"stairs": staircase(args.stairs_npz), "team_lift": record("team_lift", seed=42)}
    entries["team_push"] = push(args.both_npz, "both")
    entries["solo_push"] = push(args.left_npz, "left")
    path = Path(__file__).resolve().parents[1] / "python/robographics/data/interactions.zip"
    with ZipFile(path, "w") as archive:
        for key, run in entries.items():
            archive.writestr(
                ZipInfo(key + ".json"),
                json.dumps(run, separators=(",", ":"), allow_nan=False),
                compress_type=ZIP_DEFLATED,
                compresslevel=9,
            )
