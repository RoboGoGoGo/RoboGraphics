"""Synchronized RoboPhysics episodes with calibrated RGB, depth and instance IDs."""

import argparse
import json
import os
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .core import Renderer
from .training import _write


class RigBatch:
    """Replicate a rigid rig and compose named world frames on the input device."""

    def __init__(self, renderer, rig, count, *, names=None, device="cpu"):
        if rig._surfaces or rig._particles or rig.scene._arrays:
            raise ValueError("Expected individual rigid placements")
        self.worlds = renderer.prepare_worlds([rig.scene] * count)
        self.count = count
        self.device = device
        names = names or {}
        if device == "cpu":
            array = np.asarray
        else:
            import torch

            def array(a):
                return torch.as_tensor(a, device=device)

        self.static = array(self.worlds.transforms().reshape(count, -1, 4, 4))
        index = {id(t): i for i, t in enumerate(self.worlds._poses[: self.static.shape[1]])}
        self.groups = []
        for key, parts in rig._groups.items():
            ids = array(np.array([index[id(t)] for t, _ in parts], dtype=np.int64))
            local = array(np.asarray([pose for _, pose in parts], dtype=np.float32))
            self.groups.append((names.get(key, key), ids, local))

    def transforms(self, poses):
        """Return flat renderer placement matrices for one timestamp."""
        out = self.static.copy() if self.device == "cpu" else self.static.clone()
        for key, ids, local in self.groups:
            p = poses[key]
            if p.shape != (self.count, 4, 4):
                raise ValueError(f"Expected one 4x4 transform per world for {key}")
            parent = (
                p.astype(np.float32, copy=False)
                if self.device == "cpu"
                else p.to(dtype=local.dtype)
            )
            out[:, ids] = parent[:, None] @ local
        return out.reshape(-1, 4, 4)


def record(
    path,
    *,
    worlds=8,
    cycles=3,
    retries=2,
    seed=37,
    device="cuda",
    width=128,
    height=96,
    chunk=8,
    patch_radius=0.005,
    friction_min=0.45,
):
    """Write T+1 visual observations and T labeled intervals, one world per lane."""
    from robophysics.collection import PADS, STAGES, LiftCycles, lift_worlds
    from robophysics.task_config import host

    from .gallery import cooperative

    if type(chunk) is not int or chunk < 1:
        raise ValueError("Expected positive chunk length")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, meta = lift_worlds(
        worlds, device=device, seed=seed, patch_radius=patch_radius, friction=(friction_min, 1.25)
    )
    weak = np.arange(worlds) % 2 == 1
    c = LiftCycles(w, cycles=cycles, retries=retries, weak_first=weak)
    renderer = Renderer(
        width, height, quality="training", **({"device": "cuda"} if device == "cuda" else {})
    )
    rig = cooperative()
    mapping = RigBatch(renderer, rig, worlds, names={"crate.body": "body.0"}, device=device)
    cam = renderer.prepare_cameras([rig.camera])
    render = renderer.render_tensor if device == "cuda" else renderer.render_worlds

    def observe():
        frames = render(mapping.worlds, cam, transforms=mapping.transforms(w.poses()))
        return {
            "rgb": frames.rgb,
            "depth_m": frames.depth,
            "instance": frames.instance,
            "q": c.obs["arm.q"],
            "v": c.obs["arm.v"],
            "position_m": c.obs["body.0.position"],
            "rotation": c.obs["body.0.rotation"],
        }

    def stack(rows):
        return {key: host(w._xp.stack([r[key] for r in rows])) for key in rows[0]}

    lengths = np.zeros(worlds, dtype=np.int64)
    chunks = []
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "data.zip"
        with ZipFile(temp, "w") as z:
            frames = [observe()]
            actions = []
            for i in range(c.max_steps):
                actions.append(c.step())
                frames.append(observe())
                done = bool((c.phase >= 6).all())
                if len(actions) >= chunk or done:
                    data = stack(actions)
                    lengths += data["valid"].sum(0)
                    file = f"chunks/{len(chunks):06d}.npz"
                    chunks.append({"file": file, "start": i + 1 - len(actions), "stop": i + 1})
                    _write(z, file, {**stack(frames), **data})
                    frames = frames[-1:]
                    actions = []
                if done:
                    break
            else:
                raise RuntimeError("Collector exceeded its retry budget")
            passed = host(c.phase) == 6
            summary = {
                "worlds": worlds,
                "completed": int(passed.sum()),
                "failed": int((~passed).sum()),
                "recovered": int((passed & (host(c.errors) > 0)).sum()),
                "transitions": int(lengths.sum()),
                "placements": int(host(c.completed).sum()),
            }
            _write(
                z,
                "manifest.json",
                {
                    "format": "robographics.lift/1",
                    "summary": summary,
                    "seed": seed,
                    "instruction": f"Lift the crate together to 127 mm, hold, lower it onto the table and release. Complete {cycles} cycles.",
                    "physics": meta,
                    "cycles": cycles,
                    "retries": retries,
                    "weak_first": weak.tolist(),
                    "phases": STAGES,
                    "final_phase": host(c.phase).tolist(),
                    "misses": host(c.errors).tolist(),
                    "lengths": lengths.tolist(),
                    "dt_s": 0.04,
                    "force_sites": PADS,
                    "camera": rig.camera.calibration(width, height),
                    "instances": rig.labels,
                    "chunks": chunks,
                },
            )
        os.link(temp, path)
    return summary


def intervals(path, *, successful_only=False):
    """Yield valid rows in time order with camera observations before and after.

    Keep separate sequences by lane. The arrays are views into one chunk.
    Ground truth and outcome labels stay separate from policy observations.
    """
    with ZipFile(path) as z:
        meta = json.loads(z.read("manifest.json"))
        if meta["format"] != "robographics.lift/1":
            raise ValueError("Expected a RoboGraphics lift recording")
        lengths = np.array(meta["lengths"])
        completed = np.array(meta["final_phase"]) == meta["phases"].index("done")
        for entry in meta["chunks"]:
            with np.load(BytesIO(z.read(entry["file"])), allow_pickle=False) as arrays:
                data = dict(arrays)
            start, stop = entry["start"], entry["stop"]
            expected = np.arange(start, stop)[:, None] < lengths
            if not np.array_equal(data["valid"], expected):
                raise ValueError("Noncontiguous or inconsistent lane lengths")
            visible = ("rgb", "depth_m", "q", "v")
            truth = ("instance", "position_m", "rotation")

            def select(keys, t, j, source=data):
                return {k: source[k][t, j] for k in keys}

            for t, j in zip(*np.nonzero(expected), strict=True):
                if successful_only and not completed[j]:
                    continue
                yield {
                    "lane": int(j),
                    "step": int(t + start),
                    "time_s": (t + start) * meta["dt_s"],
                    "instruction": meta["instruction"],
                    "camera": meta["camera"],
                    "observation": select(visible, t, j),
                    "next_observation": select(visible, t + 1, j),
                    "action": data["action"][t, j],
                    "force_N": data["force_N"][t, j],
                    "terminal": bool(data["terminal"][t, j]),
                    "phase": meta["phases"][data["phase"][t, j]],
                    "ground_truth": select(truth, t, j),
                    "next_ground_truth": select(truth, t + 1, j),
                    "labels": select(
                        ("weak_grasp", "cycle", "retry", "miss", "placed", "failed"), t, j
                    ),
                }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--patch-radius", type=float, default=0.005)
    p.add_argument("--friction-min", type=float, default=0.45)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    for k, v in {
        "worlds": 8,
        "cycles": 3,
        "retries": 2,
        "seed": 37,
        "width": 128,
        "height": 96,
        "chunk": 8,
    }.items():
        p.add_argument("--" + k, type=int, default=v)
    print(json.dumps(record(**vars(p.parse_args()))))


if __name__ == "__main__":
    main()
