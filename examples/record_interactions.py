"""Build the cooperative lift and stair gallery from native RoboPhysics runs."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from roboassets import robots
from robophysics.viewer import record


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
            "low": effort.min(0).tolist() * stride,
            "high": effort.max(0).tolist() * stride,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stairs_npz", type=Path)
    args = parser.parse_args()
    entries = {"stairs": staircase(args.stairs_npz), "team_lift": record("team_lift", seed=42)}
    path = Path(__file__).resolve().parents[1] / "python/robographics/data/interactions.zip"
    with ZipFile(path, "w") as archive:
        for key, run in entries.items():
            archive.writestr(
                ZipInfo(key + ".json"),
                json.dumps(run, separators=(",", ":"), allow_nan=False),
                compress_type=ZIP_DEFLATED,
                compresslevel=9,
            )
