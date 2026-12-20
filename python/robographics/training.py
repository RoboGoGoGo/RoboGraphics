"""Stream multi-camera robotics episodes to a local archive, one observation at a time."""

import argparse
import json
import os
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from .core import Camera, Frame, Material, Renderer
from .exposure import Shutter
from .flow import recorded_surfaces, surface_flow
from .motion import BondSurface, Motion, collision_rig
from .sensors import SensorEffects, sensor_profile
from .variation import vary

_GLOBAL = Shutter()
_IDEAL = SensorEffects()


def _write(z, path, data):
    if isinstance(data, bytes):
        payload = data
    elif path.endswith(".json"):
        payload = json.dumps(data, allow_nan=False, indent=2).encode()
    else:
        stream = BytesIO()
        if any(np.asarray(a).dtype.hasobject for a in data.values()):
            raise ValueError("Expected numeric arrays")
        np.savez(stream, **data)
        payload = stream.getvalue()
    z.writestr(ZipInfo(path), payload, compress_type=ZIP_DEFLATED, compresslevel=1)


@contextmanager
def dataset(output):
    """Publish an archive only after every requested episode has completed."""
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "episodes.zip"
        with ZipFile(temp, "w") as z:
            entries = []

            def append(*args, **kwargs):
                entry = _episode(z, len(entries), *args, **kwargs)
                entries.append(entry)
                return entry

            yield append
            if not entries:
                raise ValueError("Empty dataset")
            _write(
                z,
                "manifest.json",
                {
                    "format": "robographics.episodes/1",
                    "episodes": entries,
                    "alignment": "Observation t precedes action t. Reward and success at t describe observation t+1. Frame zero is reset.",
                    "units": "Optical-axis depth in metres, seconds, forward flow in pixels (right, down).",
                    "split": "Assign the whole pair to one split. Evaluation files contain privileged labels.",
                },
            )
        os.link(temp, path)


def _attached(cam, t):
    r = t[:3, :3]
    return replace(
        cam,
        eye=tuple(r @ cam.eye + t[:3, 3]),
        target=tuple(r @ cam.target + t[:3, 3]),
        up=tuple(r @ cam.up),
    )


def _category(raw):
    if raw.startswith("probe."):
        return "robot_probe"
    if raw.startswith("body."):
        return "rigid_body"
    if raw.startswith("node."):
        return "material_node"
    return raw


def _episode(
    z,
    index,
    renderer,
    run,
    cameras,
    *,
    seed=0,
    pair=None,
    trial="default",
    classes=None,
    mounts=None,
    domain=None,
    shutter=_GLOBAL,
    effects=_IDEAL,
    source_spec=None,
    contacts=None,
    bonds=None,
    rig=None,
    tracking=None,
    photo=None,
    progress=None,
    studio_settings=None,
):
    """Write one viewer.record trajectory. Cameras are named; optional mounts are local to poses."""
    if bonds is not None and rig is not None:
        raise ValueError("Add the bond surface to the custom rig explicitly")
    frames = run["frames"]
    motion = Motion.from_record(run)
    n = len(frames) - 1
    if n < 1 or not cameras or type(seed) is not int or seed < 0:
        raise ValueError("Need actions, named cameras and a nonnegative seed")
    if any(not np.isclose(f["time"], i / motion.hz) for i, f in enumerate(frames)):
        raise ValueError("Recording timestamps disagree with control rate")
    if not all(isinstance(k, str) and k and isinstance(v, Camera) for k, v in cameras.items()):
        raise ValueError("Expected named perspective cameras")
    if mounts and (
        not mounts.keys() <= cameras.keys() or not set(mounts.values()) <= motion.frames[0].keys()
    ):
        raise ValueError("Unknown mounted camera")
    folder = f"episodes/{index:06d}"
    views = tuple(cameras.values())
    recorded = rig is None or getattr(rig, "recording", None) is run
    if rig is None:
        rig = collision_rig(run, views[0])
        tracking = {
            i + 1: run["aliases"].get(m["name"], m["name"])
            for i, m in enumerate(run["mesh"])
            if str(i) not in frames[0].get("vertices", {})
        }
        labels = {i + 1: _category(m["name"]) for i, m in enumerate(run["mesh"])}
    else:
        labels = {i: name for name, i in rig.labels.items()}
        tracking = dict(tracking or {})
    names = {i: name for name, i in rig.labels.items()}
    if bonds is not None:
        network, positions, intact = bonds
        skin = BondSurface(network["points"], network["bonds"], network["radius"] * 0.5)
        ident = max(names, default=0) + 1
        labels[ident] = names[ident] = "bonds"
        rig.scene.add(skin.mesh, Material((199, 110, 35)), instance=ident)
    if domain is not None:
        varied = vary(rig.scene, views, seed=seed, **domain)
        scene, views = varied.scene, varied.cameras
        for name, idx in varied.extras.items():
            labels[idx] = name.split(".")[0]
            names[idx] = name
            tracking[idx] = None
    else:
        scene = rig.scene
    ids = {paint[3] for parts in scene._parts.values() for _, paint in parts}
    if not ids or not tracking.keys() <= ids or (classes and not classes.keys() <= ids):
        raise ValueError("Expected valid tracked and labeled instance IDs")
    for ident in ids:
        names.setdefault(ident, f"instance.{ident}")
        labels.setdefault(ident, "unknown")
    labels.update(classes or {})
    if any(not isinstance(name, str) or not name for name in labels.values()):
        raise ValueError("Class names must be nonempty strings")
    # The name is the stable class key. Local numeric IDs are compact per episode.
    vocabulary = sorted(set(labels.values()))
    code = {key: i + 1 for i, key in enumerate(vocabulary)}
    keys = np.array(sorted(ids | {0}), dtype=np.uint32)
    codes = np.array([code[labels[int(i)]] if i else 0 for i in keys], np.uint32)
    flow_enabled = not (shutter.readout_s or effects.inverse_k1)
    trajectory = {
        "time_s": [f["time"] for f in frames],
        "action": [f["action"] for f in frames[1:]],
    }
    if (
        np.shape(trajectory["action"]) != (n, len(run["actions"]))
        or not np.isfinite(trajectory["action"]).all()
    ):
        raise ValueError("Missing or invalid action")
    _write(z, folder + "/controls.npz", trajectory)
    outcomes = {"state": [f["state"] for f in frames], "reward": [f["reward"] for f in frames[1:]]}
    if all(f["success"] is not None for f in frames[1:]):
        outcomes["success"] = [f["success"] for f in frames[1:]]
    _write(z, folder + "/evaluation/outcomes.npz", outcomes)
    if source_spec is not None:
        _write(z, folder + "/evaluation/physics.json", source_spec)
    if contacts is not None:
        if len(contacts) != n + 1:
            raise ValueError("Expected one contact list per observation")
        _write(z, folder + "/evaluation/contacts.json", contacts)
    start = {
        "geometry": run["mesh"],
        "poses": frames[0]["poses"],
        "vertices": frames[0].get("vertices", {}),
    }
    group = sha256(json.dumps(start, sort_keys=True, allow_nan=False).encode()).hexdigest()
    metadata = {
        "folder": folder,
        "start_group": group,
        "pair": folder if pair is None else pair,
        "trial": trial,
        "task": run["task"],
        "instruction": run["instruction"],
        "steps": n,
        "hz": motion.hz,
        "final_success": frames[-1]["success"],
        "seed": seed,
        "physics_seed": run["seed"],
    }
    if "physics" in run:
        metadata["variation_mode"] = (studio_settings or {}).get("variationMode", "physics")
        metadata["physics_model"] = run["physics"]["task_metadata"]["model_id"]
    cal_history = []
    bands = []

    def place(t):
        nonlocal poses
        poses = motion.sample(rig, t)
        if bonds is not None:
            u = t * motion.hz
            i = min(n, int(u + 1e-10))
            p = (
                positions[i]
                if i == n
                else positions[i] + (positions[i + 1] - positions[i]) * (u - i)
            )
            skin.update({"material.position": p, "material.intact": intact[i]})

    def mounted(_):
        return tuple(
            _attached(cam, poses[mounts[name]]) if name in mounts else cam
            for name, cam in zip(cameras, views, strict=True)
        )

    poses = {}
    bank = mounted if mounts else (views if photo is not None else renderer.prepare_cameras(views))
    previous = None
    for i in range(n + 1):
        if progress is not None:
            progress(i, len(frames))
        batch = shutter.render(renderer, scene, bank, i / motion.hz, place, photo=photo)
        if mounts and shutter.readout_s:
            record = []
            for lo, hi, t in shutter.times(i / motion.hz, renderer.height):
                place(t)
                record.append(
                    {
                        "rows": [lo, hi],
                        "time_s": t,
                        "calibration": [
                            cam.calibration(renderer.width, renderer.height) for cam in mounted(t)
                        ],
                    }
                )
            bands.append(record)
        current = mounted(0) if mounts else views
        cal = [cam.calibration(renderer.width, renderer.height) for cam in current]
        if mounts or not cal_history:
            cal_history.append(cal)
        clean = [Frame(*(a[j] for a in batch)) for j in range(len(views))]
        measured = [
            effects.apply(f, c, seed=[seed, i, j])
            for j, (f, c) in enumerate(zip(clean, cal, strict=True))
        ]
        _write(
            z,
            f"{folder}/observations/{i:06d}.npz",
            {
                "rgb": np.stack([f.rgb for f in measured]),
                "depth_m": np.stack([f.depth for f in measured]),
            },
        )
        instance = np.stack([f.instance for f in measured])
        _write(
            z,
            f"{folder}/evaluation/{i:06d}.npz",
            {
                "instance": instance,
                "semantic": codes[np.searchsorted(keys, instance)],
                "normal": np.stack([f.normal for f in measured]),
            },
        )
        if flow_enabled and previous is not None:
            prev, prev_cal = previous
            transforms = {
                ident: (motion.frames[i - 1][name], motion.frames[i][name])
                if name is not None
                else (np.eye(4), np.eye(4))
                for ident, name in tracking.items()
            }
            surfaces = recorded_surfaces(run, motion, i - 1) if recorded else {}
            results = [
                surface_flow(a, b, c, d, transforms, surfaces)
                for a, b, c, d in zip(prev, clean, prev_cal, cal, strict=True)
            ]
            _write(
                z,
                f"{folder}/evaluation/flow_{i - 1:06d}.npz",
                {
                    "flow_px": np.stack([r[0] for r in results]),
                    "valid": np.stack([r[1] for r in results]),
                    "particle_estimate": np.stack([r[2] for r in results]),
                },
            )
        previous = clean, cal
    _write(
        z,
        folder + "/task.json",
        {
            **metadata,
            "actions": run["actions"],
            "units": run["units"],
            "low": run["low"],
            "high": run["high"],
            "state_names": run["names"],
            "instances": names,
            "classes": code,
            "instance_class": labels,
            "views": list(cameras),
            "mounts": mounts,
            "calibration": cal_history,
            "band_calibration": bands,
            "color_renderer": "cycles" if photo is not None else "wgpu",
            "geometry": "rasterized front surface",
            "quality": "training" if renderer._training else "studio",
            "adapter": renderer.adapter,
            "effects": asdict(effects),
            "shutter": asdict(shutter),
            "flow": flow_enabled,
            "light": asdict(scene.light),
            "randomized": domain is not None
            or (studio_settings is not None and int(studio_settings.get("variant", -1)) >= 0),
            "studio": studio_settings,
        },
    )
    return metadata


def _pair_cameras(spec):
    lens = spec["camera"]
    eye = np.asarray(lens["eye_m"])
    target = np.asarray(spec["config"]["kwargs"]["scene"]["cameras"]["side"]["target"])
    basis = np.asarray(lens["world_to_camera_basis"])
    k = (lens["focal_px"], lens["focal_px"], *lens["center_px"])
    side = Camera(
        tuple(eye),
        tuple(eye + basis[2] * np.linalg.norm(eye - target)),
        up=tuple(-basis[1]),
        intrinsics=k,
        near=lens["near_m"],
    )
    offset = eye - target
    other = target + np.array([-abs(offset[1]) * 0.65, offset[1] * 0.55, abs(offset[1]) * 0.72])
    return {
        "side": side,
        "oblique": Camera(tuple(other), tuple(target), intrinsics=k, near=lens["near_m"]),
    }


def export_pairs(
    source,
    output,
    *,
    seed=0,
    randomize=False,
    shutter=_GLOBAL,
    effects=_IDEAL,
    quality="studio",
    photo=None,
):
    """Verify each recorded control sequence against RoboPhysics before committing its images."""
    from robophysics.viewer import record

    with ZipFile(source) as src, dataset(output) as append:
        manifest = json.loads(src.read("manifest.json"))
        if manifest.get("format") != "robophysics.paired-trials/2":
            raise ValueError("Expected a RoboPhysics paired-trials/2 archive")
        sizes = {}
        pairs = {}
        total = 0
        resets = {}
        for row in manifest["episodes"]:
            folder, trial = row["folder"], row["trial"]
            if trial not in ("default", "comparison") or trial in pairs.setdefault(folder, set()):
                raise ValueError("Invalid or duplicate trial")
            pairs[folder].add(trial)
            config = src.read(folder + "/task.json")
            spec = json.loads(config)
            h, w = spec["config"]["camera_size"]
            if (w, h) not in sizes:
                sizes[w, h] = Renderer(w, h, quality=quality, shadow_size=512)
            cameras = _pair_cameras(spec)
            with np.load(
                BytesIO(src.read(folder + "/" + trial + ".npz")), allow_pickle=False
            ) as saved:
                run = record(spec["config"], saved["action"].tolist(), seed=spec["seed"])
                frames = run["frames"]
                if (
                    {m["name"]: i + 1 for i, m in enumerate(run["mesh"])}
                    != spec["camera"]["instances"]
                    or len(frames) != row["steps"] + 1
                    or frames[-1]["success"] != row["final_success"]
                ):
                    raise ValueError("Replay labels or length differ from recording")
                for name, key, start in [
                    ("state", "state", 0),
                    ("time_s", "time", 0),
                    ("success", "success", 1),
                    ("reward", "reward", 1),
                ]:
                    values = np.asarray([f[key] for f in frames[start:]])
                    if saved[name].shape != values.shape or not np.allclose(
                        saved[name], values, atol=1.0e-8, rtol=1.0e-7
                    ):
                        raise ValueError(f"Replay mismatch in {folder}/{trial} {name}")
                if list(run["actions"]) != list(spec["action_names"]) or list(run["names"]) != list(
                    spec["state_names"]
                ):
                    raise ValueError("Changed action or state ordering")
                model = spec["config"]["kwargs"]["scene"]["model"]
                bonds = None
                if "network" in model:
                    bonds = (
                        model["network"],
                        saved["physics.material.position"],
                        saved["physics.material.intact"],
                    )
                domain = None
                if randomize:
                    domain = {
                        "center": (0.0, 0.0, 0.07),
                        "radius": 0.19,
                        "floor_z": model.get("floor"),
                        "clutter": 4 if model.get("floor") is not None else 0,
                        "backdrop": True,
                    }
                pair_seed = int(
                    np.random.SeedSequence([seed, *folder.encode()]).generate_state(1)[0]
                )
                entry = append(
                    sizes[w, h],
                    run,
                    cameras,
                    seed=pair_seed,
                    pair=folder,
                    trial=trial,
                    classes={
                        ident: name.removesuffix(".body")
                        for name, key in spec["aliases"].items()
                        if key.startswith("body.")
                        and (ident := spec["camera"]["instances"].get(key)) is not None
                    },
                    domain=domain,
                    shutter=shutter,
                    photo=photo,
                    effects=effects,
                    bonds=bonds,
                    source_spec=spec,
                    contacts=json.loads(src.read(folder + "/" + trial + "_contacts.json")),
                )
                if resets.setdefault(folder, entry["start_group"]) != entry["start_group"]:
                    raise ValueError("Paired trials start from different geometry")
                total += entry["steps"]
        if any(len(v) != 2 for v in pairs.values()):
            raise ValueError("Missing comparison or default trial")
    return len(manifest["episodes"]), total


def samples(path, *, task=None, success_only=True, groups=None):
    """Yield instruction, per-camera observations, validity and the next action.

    This reader never opens evaluation files. Filter to one control contract before batching.
    """
    with ZipFile(path) as z:
        doc = json.loads(z.read("manifest.json"))
        if doc["format"] != "robographics.episodes/1":
            raise ValueError("Unknown episode archive")
        for ep in doc["episodes"]:
            if (
                (task is not None and ep["task"] != task)
                or (success_only and ep["final_success"] is not True)
                or (groups is not None and ep["start_group"] not in groups)
            ):
                continue
            root = ep["folder"]
            spec = json.loads(z.read(root + "/task.json"))
            with np.load(BytesIO(z.read(root + "/controls.npz")), allow_pickle=False) as control:
                actions = control["action"].astype(np.float32)
            if len(actions) != ep["steps"] or not np.isfinite(actions).all():
                raise ValueError("Inconsistent episode controls")
            for i, action in enumerate(actions):
                inputs = {}
                valid = {}
                with np.load(
                    BytesIO(z.read(f"{root}/observations/{i:06d}.npz")), allow_pickle=False
                ) as f:
                    rgb, depth = f["rgb"], f["depth_m"]
                    for j, name in enumerate(spec["views"]):
                        inputs[name + "_rgb"] = rgb[j].transpose(2, 0, 1).astype(np.float32) / 255.0
                        inputs[name + "_depth_m"] = depth[j]
                        valid[name + "_rgb"] = np.ones_like(inputs[name + "_rgb"], dtype=bool)
                        valid[name + "_depth_m"] = np.isfinite(depth[j]) & (depth[j] > 0)
                yield {
                    "instruction": ep["instruction"],
                    "observations": inputs,
                    "valid": valid,
                    "action": action[None],
                    "action_valid": np.ones(1, dtype=bool),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--randomize", action="store_true")
    sensor = parser.add_mutually_exclusive_group()
    sensor.add_argument("--noise", action="store_true")
    sensor.add_argument("--profile", help="freiburg1-room or sensor profile JSON")
    parser.add_argument("--quality", choices=("training", "studio"), default="studio")
    parser.add_argument(
        "--photo", choices=("CPU", "CUDA", "OPTIX"), help="Path-trace RGB for every sample (slow)"
    )
    parser.add_argument("--environment", type=Path)
    args = parser.parse_args()
    if args.environment and not args.photo:
        parser.error("--environment requires --photo")
    effects = (
        SensorEffects(
            shot_noise=0.25,
            vignette=0.3,
            depth_sigma_per_m2=0.003,
            depth_step_m=0.001,
            edge_dropout=0.15,
        )
        if args.noise
        else SensorEffects()
    )
    shutter = Shutter()
    if args.profile:
        effects, shutter = sensor_profile(args.profile)
    n, total = export_pairs(
        args.source,
        args.output,
        seed=args.seed,
        randomize=args.randomize,
        effects=effects,
        shutter=shutter,
        quality=args.quality,
        photo={"device": args.photo, "environment": args.environment} if args.photo else None,
    )
    print(f"Wrote {n} episodes and {total} transitions to {args.output}")


if __name__ == "__main__":
    main()
