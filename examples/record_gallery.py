"""Rebuild the standalone Studio assets and control recordings from the sibling projects."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import roboassets as ra
import robophysics
from roboassets.solids import body_frame
from robographics.core import _FINISH
from roboscenario.scara import DT, GOALS, STEPS, RelayBench

ROOT = Path(__file__).resolve().parents[1] / "python/robographics/data"
KITCHEN = (
    "electric_kettle",
    "stoneware_diner_mug",
    "slot_toaster",
    "olive_oil",
    "pepper_jar",
    "honey_jar",
    "tea_box",
    "mill",
    "coffee_tin",
    "rice_bowl",
    "milk_bottle",
)
STRIDE = 25


def matrix(t):
    return np.r_[t[:3, 3], t[:3, :3].ravel()].tolist()


def transfer(b, goal, force, outcome, data):
    # One 10 Hz action chunk includes every applied effort, in execution order.
    joints = b.arm.physics.joint_names
    links = ["base", *joints, "left", "right"]
    units = ["Nm", "Nm", "N", "Nm", "N", "N"]
    frames = []
    for tick in range(0, STEPS + 1, STRIDE):
        q = np.clip(data["q"][tick], *b.arm.physics.limits.T)
        transforms = b.arm.rig.transforms(dict(zip(joints, q, strict=True)))
        poses = [matrix(b.arm.base.root @ transforms[n]) for n in links[:-2]]
        for j, p in enumerate(b.objects):
            t = np.eye(4)
            t[:3, 3] = data["position"][tick, j]
            t[:3, :3] = data["rotation"][tick, j]
            poses.append(matrix(t @ np.linalg.inv(body_frame(p.asset)[0])))
        success = bool(tick == STEPS and outcome["passed"])
        frames.append(
            {
                "time": tick * DT,
                "poses": poses,
                "action": data["effort"][tick - STRIDE : tick].ravel().tolist() if tick else None,
                "state": data["q"][tick].tolist(),
                "reward": float(success),
                "success": success,
            }
        )
    return {
        "task": "relay-transfer",
        "instruction": GOALS[goal],
        "hz": round(1 / (STRIDE * DT)),
        "seed": 0,
        "mesh": [{"name": n} for n in links],
        "aliases": {},
        "names": list(joints),
        "actions": [f"{j}[{i}]" for i in range(STRIDE) for j in joints],
        "units": units * STRIDE,
        "low": (-b.arm.physics.effort).tolist() * STRIDE,
        "high": b.arm.physics.effort.tolist() * STRIDE,
        "frames": frames,
        "source": {
            "goal": goal,
            "grip_n": force,
            "control_hz": round(1 / DT),
            "outcome": outcome,
            "targets": b.targets,
            "command_order": "tick then joint",
            "reward": "binary terminal pass",
            "joints": list(joints),
        },
    }


def build(output, cache=None):
    def write(path, data):
        if not isinstance(data, bytes):
            data = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        output.writestr(ZipInfo(path), data, compress_type=ZIP_DEFLATED, compresslevel=9)

    b = RelayBench()
    owners = {k: j.name for j in b.arm.rig.joints for k in j.members}
    meshes = {}
    places = [b.table, b.arm.base, *b.objects, *[ra.Place(n, ra.load(n)) for n in KITCHEN]]
    for place in places:
        view = ra.Visuals([place], label_resolution=0)
        lookup = {
            id(t): (mesh, paint) for mesh, parts in view.scene._parts.items() for t, paint in parts
        }
        pieces = []
        for (_, part), members in view._members.items():
            for live, local in members:
                mesh, p = lookup[id(live)]
                idx = meshes.setdefault(mesh._data, len(meshes))
                rgb = np.rint(np.array(p[:3]) ** (1 / 2.2) * 255).astype(int).tolist()
                pieces.append(
                    [
                        owners.get(part, "base") if place == b.arm.base else place.name,
                        idx,
                        [rgb, p[4], p[5], _FINISH[int(p[6])], p[7]],
                        local.tolist(),
                    ]
                )
        write(place.name + ".json", {"pieces": pieces, "bounds": place.bounds.tolist()})
    for data, i in meshes.items():
        write(f"{i}.mesh", data)
    for force, name in [(3, "warehouse"), (0.05, "weak")]:
        if cache:
            with np.load(cache / f"{force}.npz") as z:
                trace = dict(z)
            from roboscenario.scara import score

            result = score("left-right", b.targets, trace)
        else:
            result, trace = b.execute("left-right", grip_n=force)
        assert result["passed"] == (force == 3)
        write(name + ".json", transfer(b, "left-right", force, result, trace))
    with ZipFile(Path(robophysics.__file__).resolve().parents[1] / "docs/replays.zip") as archive:
        for key in ["gripper", "door", "curved_pick", "cascade", "beam"]:
            file = next(p for p in archive.namelist() if Path(p).name == key + ".html")
            html = archive.read(file).decode()
            run = json.loads(
                html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
            )["run"]
            write(key + ".json", run)


if __name__ == "__main__":
    with ZipFile(ROOT / "gallery.zip", "w") as out:
        build(out)
