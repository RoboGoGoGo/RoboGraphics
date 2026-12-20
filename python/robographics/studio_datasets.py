"""Studio jobs and inspection of explicitly registered local episode archives."""

import json
import shutil
from concurrent.futures import CancelledError, ThreadPoolExecutor
from copy import copy
from io import BytesIO
from pathlib import Path
from threading import Event, Lock
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import numpy as np

from .core import Frame, Renderer
from .sensors import calibrated_camera
from .studio_capture import flow_color, number
from .training import dataset

RESOLUTIONS = {"tiny": (128, 96), "compact": (256, 160), "full": (480, 300)}


def manifest(path):
    try:
        with ZipFile(path) as src:
            doc = json.loads(src.read("manifest.json"))
    except (BadZipFile, KeyError) as exc:
        raise ValueError(f"Invalid episode archive: {path.name}") from exc
    if doc.get("format") != "robographics.episodes/1" or not doc.get("episodes"):
        raise ValueError("Expected a RoboGraphics episode archive")
    return doc["episodes"]


def mosaic(images):
    if len(images) == 4:
        return np.vstack((np.hstack(images[:2]), np.hstack(images[2:])))
    return np.hstack(images)


def read(path, p, *, metadata=False):
    rows = manifest(path)
    if metadata:
        return {"episodes": rows}
    row = rows[number(p, "episode", 0, 0, len(rows) - 1, True)]
    i = number(p, "frame", 0, 0, row["steps"], True)
    channel = p.get("channel", "rgb")
    with ZipFile(path) as src:

        def file(key):
            return src.read(row["folder"] + "/" + key)

        def arrays(key):
            with np.load(BytesIO(file(key)), allow_pickle=False) as data:
                return dict(data)

        task = json.loads(file("task.json"))
        if channel == "telemetry":
            controls = arrays("controls.npz")
            outcomes = arrays("evaluation/outcomes.npz")
            return {
                "actions": task["actions"],
                "units": task["units"],
                "views": task["views"],
                "commands": controls["action"].tolist(),
                "times": controls["time_s"].tolist(),
                "states": outcomes["state"].tolist(),
                "names": task["state_names"],
                "reward": outcomes["reward"].tolist(),
                "flow": task["flow"],
                "mounts": task.get("mounts"),
                "effects": task.get("effects"),
            }
        if channel == "flow":
            if not task["flow"] or i == row["steps"]:
                raise ValueError("This observation has no outgoing flow")
            data = arrays(f"evaluation/flow_{i:06}.npz")
            return mosaic(
                [
                    flow_color(x)
                    for x in zip(
                        data["flow_px"],
                        data["valid"],
                        data.get("particle_estimate", np.zeros_like(data["valid"])),
                        strict=True,
                    )
                ]
            )
        from .studio import display

        obs = arrays(f"observations/{i:06}.npz")
        ev = arrays(f"evaluation/{i:06}.npz")
        if channel not in ("rgb", "depth", "instance", "semantic", "normal"):
            raise ValueError("Unknown archive channel")
        cal = task["calibration"]
        frames = [
            Frame(*parts)
            for parts in zip(
                obs["rgb"],
                obs["depth_m"],
                ev["semantic" if channel == "semantic" else "instance"],
                ev["normal"],
                strict=True,
            )
        ]
        cams = [calibrated_camera(c) for c in cal[i if len(cal) > 1 else 0]]
        images = [display(f, channel, c) for f, c in zip(frames, cams, strict=True)]
        return mosaic(images)


def physics_profile(key):
    try:
        from robophysics.diversity import TASKS
    except ImportError:
        return None
    name = {"kitchen": "curved_pick", "workbench": "gripper"}.get(key, key.removeprefix("physics-"))
    return name if name in TASKS else None


def generate(studio, p, output, progress):
    key = p.get("scene", "workbench")
    n = number(p, "count", 1, 1, 256, True)
    w, h = RESOLUTIONS[p.get("resolution", "tiny")]
    multi = p.get("allViews") == "1"
    seed = number(p, "variant", -1, -1, 2**31 - 1, True)
    mode = p.get("variationMode", "visual")
    if mode not in ("visual", "physics", "dynamics", "reset", "both"):
        raise ValueError("Unknown variation mode")
    fresh = mode != "visual"
    profile = physics_profile(key)
    if fresh and not profile:
        raise ValueError("No live RoboPhysics profile for this scene")
    physics_seed = number(p, "physicsSeed", 0, 0, 2**31 - 1, True)
    change_appearance = mode in ("visual", "both")
    if change_appearance and n > 1 and seed < 0:
        seed = 0
    if (change_appearance and seed + n > 2**31) or (fresh and physics_seed + n > 2**31):
        raise ValueError("Reduce the variation seed")
    first = studio.plan(p, multi)
    if not first.rig.recording or not first.rig.recording.get("actions"):
        raise ValueError("Training export requires a control recording")
    frames = len(first.motion.frames)
    keys = [key]
    if p.get("paired") == "1":
        if fresh:
            keys = [key, key]
        elif key in ("team_push", "solo_push"):
            keys = ["team_push", "solo_push"]
        elif key not in ("warehouse", "weak"):
            raise ValueError("Choose the SCARA transfer to capture paired grips")
        else:
            keys = ["warehouse", "weak"]
    total = frames * n * len(keys)
    estimated = total * len(first.views) * w * h * 42
    if estimated > min(8 * 1024**3, shutil.disk_usage(output.parent).free * 0.85):
        raise ValueError(
            "Reduce the resolution, view count or number of variations for this export"
        )
    renderer = Renderer(w, h, quality="studio", shadow_size=1024)
    with dataset(output) as append:
        for j in range(n * len(keys)):
            trial = keys[j % len(keys)]
            index, lane = divmod(j, len(keys))
            options = dict(
                p, scene=trial, variant=str(seed + (index if change_appearance else 0)), frame="0"
            )
            if fresh:
                options["physicsSeed"] = str(physics_seed + index)
                if lane == 0:
                    from robophysics.diversity import simulate

                    runs = simulate(
                        profile,
                        seed=physics_seed + index,
                        reset=mode != "dynamics",
                        dynamics=mode != "reset",
                        paired=len(keys) == 2,
                        progress=lambda i, n, start=j * frames: progress(start, total),
                    )
            plan = studio.plan(options, multi)
            rig = copy(plan.rig)
            rig.scene = plan.scene
            run = rig.recording
            pair = f"relay-transfer-{plan.seed}" if key in ("weak", "warehouse") else key
            if key in ("team_push", "solo_push"):
                pair = f"shared-push-{plan.seed}"
            if fresh:
                live = runs[lane]
                if (
                    live["mesh"] != run["mesh"]
                    or live["aliases"] != run["aliases"]
                    or live["hz"] != run["hz"]
                    or len(live["frames"]) != frames
                ):
                    raise ValueError(
                        "Recording differs from installed RoboPhysics geometry or timing"
                    )
                run = rig.recording = live
                trial = run["physics"]["trial"]
                pair = f"{profile}-{mode}-{run['seed']}-{plan.seed}"

            def tick(i, _, start=j * frames):
                progress(start + i, total)

            append(
                renderer,
                run,
                plan.views,
                rig=rig,
                tracking=rig.tracking,
                mounts=plan.mounts,
                seed=max(0, plan.seed),
                pair=pair,
                trial=trial,
                shutter=plan.shutter,
                effects=plan.effects,
                studio_settings=options,
                source_spec=run.get(
                    "physics", run.get("source", run.get("telemetry", run.get("gait")))
                ),
                progress=tick,
                contacts=[f["contacts"] for f in run["frames"]]
                if all("contacts" in f for f in run["frames"])
                else None,
            )
        progress(total, total)


class Library:
    """One bounded background job with a separate owner for its GPU state."""

    def __init__(self, studio, archives, folder=Path("runs/studio")):
        self.studio = studio
        self.folder = folder
        self.pool = ThreadPoolExecutor(1)
        self.cancel = Event()
        self.lock = Lock()
        self.state = {"status": "idle"}
        self.paths = []
        for path in archives:
            manifest(path)
            self.paths.append(path)

    def close(self):
        self.cancel.set()
        self.pool.shutdown(wait=True, cancel_futures=True)

    def info(self):
        # Stable indices keep existing download links pointed at the same file.
        state = self.state
        names = [p.name if p.is_file() else None for p in self.paths]
        if state["status"] == "ready" and names[state["archive"]] is None:
            state = {"status": "idle"}
        return {**state, "archives": names}

    def path(self, p):
        return self.paths[number(p, "archive", -1, 0, len(self.paths) - 1, True)]

    def submit(self, p):
        with self.lock:
            if self.state["status"] == "running":
                raise ValueError("An export is already running")
            self.folder.mkdir(parents=True, exist_ok=True)
            self.cancel.clear()
            self.state = {"status": "running", "done": 0, "total": 1}
            self.pool.submit(self._worker, p)
            return self.info()

    def _worker(self, p):
        from .studio import Studio

        def update(done, total):
            if self.cancel.is_set():
                raise CancelledError
            self.state = {"status": "running", "done": done, "total": total}

        try:
            path = self.folder / f"episodes-{uuid4().hex[:12]}.zip"
            studio = Studio(self.studio.archive)
            generate(studio, p, path, update)
            self.paths.append(path)
            self.state = {
                "status": "ready",
                "archive": len(self.paths) - 1,
                "bytes": path.stat().st_size,
            }
        except CancelledError:
            self.state = {"status": "cancelled"}
        except Exception as exc:  # noqa: BLE001 - report failures from the worker to the browser
            self.state = {"status": "failed", "error": str(exc)}
