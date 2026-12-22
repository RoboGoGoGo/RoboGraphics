"""Local browser studio. Only the render worker owns native GPU state."""

import argparse
import json
import os
import shutil
import sys
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import parse_qsl, urlsplit
from zipfile import ZipFile

import numpy as np

from . import laboratory
from .core import Camera, Light, Renderer
from .gallery import FEATURES, bindings, featured, recording
from .motion import Motion, Rig, collision_rig
from .photography import GLASS, executable
from .sensors import sensor_profile
from .studio_capture import Capture, appearance, benchmark, cameras, flow_color
from .studio_capture import number as _number
from .studio_datasets import Library, physics_profile, read

LAB_DEMOS = {"beam", "cascade", "team_lift", "gripper", "door"}
SCENES = {
    **FEATURES,
    "workbench": (
        "Assembly bench",
        "Watch the jaws close around a ball at the inspection station.",
    ),
    "gripper": ("Parallel gripper", "Watch the jaws close around the free ball."),
    "door": ("Cabinet door", "Follow the probe as it pushes the hinged door open."),
}
SIZES = {
    "small": (640, 400),
    "standard": (960, 600),
    "large": (1600, 1000),
    "thumb": (320, 200),
    "tile": (480, 300),
}
CHANNELS = ("rgb", "depth", "instance", "normal", "flow")


def _archive():
    try:
        import robophysics
    except ImportError:
        return None
    root = Path(robophysics.__file__).resolve().parents[1]
    path = root / "docs/replays.zip"
    return path if path.is_file() else None


def _fit(points):
    lo, hi = points.min(0), points.max(0)
    center = (lo + hi) / 2
    span = max(float(np.linalg.norm(hi - lo)), 0.03)
    eye = center + np.array([0.63, -1.24, 0.71]) * span
    return Camera(tuple(eye), tuple(center), near=span * 0.002, far=span * 20), Light(
        target=tuple(center), radius=span * 1.35
    )


def _replay_bounds(data, motion):
    """Bound the full trajectory including local deformation, rotation and particle births."""
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for mesh in data["mesh"]:
        key = data["aliases"].get(mesh["name"], mesh["name"])
        rest = np.asarray(mesh["xyz"]).reshape(-1, 3)
        radius = mesh.get("radius", 0)
        for frame, vertices in zip(motion.frames, motion.vertices, strict=True):
            xyz = np.asarray(vertices.get(key, rest)).reshape(-1, 3)
            if not len(xyz):
                continue
            t = frame[key]
            points = xyz @ t[:3, :3].T + t[:3, 3]
            lo = np.minimum(lo, points.min(0) - radius)
            hi = np.maximum(hi, points.max(0) + radius)
    if not np.isfinite([lo, hi]).all():
        raise ValueError("Replay has no finite geometry")
    return np.stack((lo, hi))


def display(frame, channel, camera):
    if channel == "rgb":
        return frame.rgb
    if channel == "depth":
        distance = np.linalg.norm(np.subtract(camera.eye, camera.target))
        v = np.clip(1.5 - frame.depth / distance, 0, 1)
        ramp = np.array(
            [[32, 20, 73], [50, 73, 150], [34, 146, 166], [77, 204, 150], [250, 232, 108]]
        )
        rgb = np.stack([np.interp(v, np.linspace(0, 1, len(ramp)), c) for c in ramp.T], axis=-1)
    elif channel == "normal":
        rgb = np.clip((frame.normal + 1) * 127.5, 0, 255)
    else:
        rgb = frame.instance[:, :, None] * np.array([71, 141, 225], np.uint32) % 251
    rgb[frame.instance == 0] = 0
    return rgb.astype(np.uint8)


def _image(rgb, ext):
    from PIL import Image

    output = BytesIO()
    Image.fromarray(rgb).save(output, format=ext, quality=93)
    return output.getvalue()


class Studio:
    def __init__(self, archive=None, models=(), *, environment=None, device="CPU"):
        self.measured = sensor_profile("freiburg1-room")
        self.environment = environment
        self.device = device
        self.titles = dict(SCENES)
        self.archive = archive
        self.models = {}
        self.entries = {}
        self.load = lru_cache(maxsize=4)(self._load)
        self.renderer = lru_cache(maxsize=5)(self._renderer)
        self.appearance = lru_cache(maxsize=6)(appearance)
        for i, file in enumerate(models):
            key = f"model-{i}"
            self.models[key] = file
            self.titles[key] = (file.stem, "Imported local model. Geometry is visual only.")
        if archive:
            with ZipFile(archive) as z:
                for name in sorted(z.namelist()):
                    if name.endswith(".html"):
                        key = "physics-" + Path(name).stem
                        self.entries[key] = name
                        scene = Path(name).stem
                        entry = laboratory.catalog().get(scene, {})
                        self.titles[key] = (
                            entry.get("title", scene.replace("_", " ").capitalize()),
                            "RoboPhysics replay",
                        )

    def _load(self, key, geometry="detailed"):
        if geometry not in ("detailed", "collision"):
            raise ValueError("Unknown geometry")
        fitted = False
        data = None
        if key in LAB_DEMOS:
            data = recording(key)
        elif key in SCENES:
            rig, motion, data = featured(key)
        elif key in self.models:
            from .assets import load_asset

            asset = load_asset(self.models[key])
            rig = Rig(*_fit(asset.bounds))
            asset.add_to(rig.scene)
            motion = Motion(1, [{}])
        elif key in self.entries:
            with ZipFile(self.archive) as z:
                html = z.read(self.entries[key]).decode()
            marker = '<script id="data" type="application/json">'
            data = json.loads(html.split(marker, 1)[1].split("</script>", 1)[0])["run"]
            self.titles[key] = (self.titles[key][0], data["instruction"])
        else:
            raise ValueError("Unknown scene")
        if key in self.entries or key in LAB_DEMOS:
            motion = Motion.from_record(data)
            bounds = _replay_bounds(data, motion)
            fitted = laboratory.compatible(data)
            if fitted:
                rig = laboratory.build(data, bounds, detailed=geometry == "detailed")
                motion.apply(rig, 0)
            else:
                rig = collision_rig(data, *_fit(bounds))
        rig.fitted = fitted
        rig.recording = data
        rig.tracking = bindings(rig, motion)
        for ident in getattr(rig, "untracked", ()):
            rig.tracking.pop(ident, None)
        return rig, motion, rig.scene.light

    def _renderer(self, size):
        return Renderer(*SIZES[size], shadow_size=1024)

    def plan(self, p, multi=False):
        if p.get("size", "standard") not in SIZES or p.get("channel", "rgb") not in CHANNELS:
            raise ValueError("Unknown size or channel")
        return Capture(self, p, multi=multi)

    def render(self, p, photo=None):
        plan = self.plan(p)
        frames, views, _, _ = plan.capture(self.renderer(p.get("size", "standard")), photo=photo)
        return frames[0], views[0]

    def output(self, p, *, npz=False):
        channel = p.get("channel", "rgb")
        multi = p.get("grid") == "1"
        plan = self.plan(p, multi)
        frames, cams, cal, flows = plan.capture(
            self.renderer(p.get("size", "standard")), flow=npz or channel == "flow"
        )
        if npz:

            def collect(items):
                return np.stack(items) if multi else items[0]

            entries = {
                "rgb": collect([f.rgb for f in frames]),
                "depth_m": collect([f.depth for f in frames]),
                "instance": collect([f.instance for f in frames]),
                "normal": collect([f.normal for f in frames]),
                "K": collect([c["K"] for c in cal]),
                "camera_to_world_cv": collect([c["camera_to_world_cv"] for c in cal]),
                "time_s": plan.index / plan.motion.hz,
                "settings": json.dumps(p),
                "views": list(plan.views),
                "labels": json.dumps(plan.rig.labels),
            }
            if flows:
                for j, k in enumerate(("flow_px", "valid", "particle_estimate")):
                    entries[k] = collect([f[j] for f in flows])
            buf = BytesIO()
            np.savez_compressed(buf, **entries)
            return buf.getvalue(), "application/octet-stream", "frame.npz"
        if channel == "flow":
            if plan.effects.inverse_k1:
                raise ValueError("Optical flow requires rectified images")
            rgb = (
                [flow_color(f) for f in flows] if flows else [np.zeros_like(f.rgb) for f in frames]
            )
        else:
            rgb = [display(f, channel, c) for f, c in zip(frames, cams, strict=True)]
        if multi:
            return np.vstack((np.hstack(rgb[:2]), np.hstack(rgb[2:])))
        return rgb[0]

    def request(self, path, p):
        key = p.get("scene", "workbench")
        if path == "/catalog":
            return {
                "items": [[k, v[0]] for k, v in self.titles.items()],
                "groups": {
                    k: laboratory.catalog()
                    .get(k.removeprefix("physics-"), {})
                    .get("category", "Other")
                    for k in self.entries
                },
                "photo": bool(executable()),
                "adapter": self.renderer("standard").adapter,
            }
        rig, motion, _ = self.load(key, p.get("geometry", "detailed"))
        if path == "/scene":
            run = rig.recording
            views, mounts = cameras(key, rig, motion)
            x, y, z = np.subtract(rig.camera.eye, rig.camera.target)
            return {
                "fitted": rig.fitted,
                "azimuth": np.degrees(np.arctan2(y, x)),
                "elevation": np.degrees(np.arctan2(z, np.hypot(x, y))),
                "name": self.titles[key][0],
                "instruction": self.titles[key][1],
                "hz": motion.hz,
                "frames": len(motion.frames),
                "views": {k: {"fov": v.fovy, "mount": mounts.get(k)} for k, v in views.items()},
                "task": run.get("task") if run else None,
                "physicsProfile": physics_profile(key),
                "gait": run.get("gait") if run else None,
                "readings": [
                    [
                        f["state"][run["names"].index(name)]
                        for name in ("position.2", "left.0", "right.0", "left.2", "right.2")
                    ]
                    for f in run["frames"]
                ]
                if key == "team_lift"
                else None,
                "goal": run.get("instruction") if run else None,
                "actions": run.get("actions", []) if run else [],
                "units": run.get("units", []) if run else [],
                "commands": [f.get("action") for f in run["frames"][1:]] if run else [],
                "outcome": run["frames"][-1].get("success") if run else None,
                "source": run.get("source") if run else None,
                "dynamic": bool(motion.vertices and any(motion.vertices)),
                "exportable": bool(
                    run
                    and run.get("actions")
                    and len(run["frames"]) > 1
                    and all(f.get("action") is not None for f in run["frames"][1:])
                ),
                "fov": rig.camera.fovy,
                "parts": rig.scene.part_count,
                "triangles": rig.scene.triangle_count,
            }
        if path == "/clip":
            return self.clip(p, motion)
        if path == "/thumb":
            step = len(motion.frames) // 2
            if rig.fitted:
                step = min(
                    laboratory.catalog()[rig.recording["example"]]["step"], len(motion.frames) - 1
                )
            p = {**p, "scene": key, "size": "thumb", "frame": step}
        if path == "/photo":
            ident = _number(p, "glass", 0, 0, 2**24 - 1, True)
            frame, _ = self.render(
                p,
                photo={
                    "samples": _number(p, "samples", 16, 1, 64, True),
                    "environment": self.environment,
                    "device": self.device,
                    "materials": {ident: GLASS} if ident else None,
                },
            )
            return _image(frame.rgb, "PNG"), "image/png", "photo.png"
        if path == "/inspect":
            frame, _cam = self.render(p)
            h, w = frame.depth.shape
            x = _number(p, "x", -1, 0, w - 1, True)
            y = _number(p, "y", -1, 0, h - 1, True)
            ident = int(frame.instance[y, x])
            return {
                "instance": ident,
                "name": next((k for k, v in rig.labels.items() if v == ident), None),
                "depth": float(frame.depth[y, x]),
                "normal": frame.normal[y, x].tolist(),
                "rgb": frame.rgb[y, x].tolist(),
            }
        if path == "/calibration":
            plan = self.plan(p, True)
            return {
                name: cam.calibration(*SIZES[p.get("size", "standard")])
                for name, cam in zip(plan.views, plan.poses(motion.frames[plan.index]), strict=True)
            }
        if path == "/benchmark":
            plan = self.plan(p, p.get("grid") == "1")
            return benchmark(
                plan, self.renderer(p.get("size", "standard")), _number(p, "steps", 12, 3, 80, True)
            )
        if path == "/npz":
            return self.output(p, npz=True)
        rgb = self.output(p)
        if path == "/png":
            return _image(rgb, "PNG"), "image/png", "view.png"
        if path in ("/preview", "/thumb"):
            return _image(rgb, "JPEG"), "image/jpeg", ""
        raise ValueError("Unknown request")

    def clip(self, p, motion):
        import imageio_ffmpeg

        with TemporaryDirectory() as folder:
            out = Path(folder) / "clip.mp4"
            if p.get("size", "standard") not in SIZES:
                raise ValueError("Unknown size")
            writer = imageio_ffmpeg.write_frames(
                str(out),
                tuple(
                    d * (2 if p.get("grid") == "1" else 1) for d in SIZES[p.get("size", "standard")]
                ),
                fps=motion.hz,
                codec="libx264",
                quality=8,
                macro_block_size=1,
                ffmpeg_log_level="error",
            )
            writer.send(None)
            try:
                for i in range(len(motion.frames)):
                    writer.send(self.output(dict(p, frame=i)).tobytes())
            finally:
                writer.close()
            return out.read_bytes(), "video/mp4", "scene.mp4"


def server(studio, port, archives=()):
    # A checkout can be updated while Studio is running. Keep the browser
    # interface paired with the Python API that started this server.
    assets = files("robographics").joinpath("studio_data")
    ui = {
        "/": (assets.joinpath("index.html").read_bytes(), "text/html"),
        "/studio.css": (assets.joinpath("studio.css").read_bytes(), "text/css"),
        "/studio.js": (assets.joinpath("studio.js").read_bytes(), "text/javascript"),
    }
    library = Library(studio, archives)
    instance = os.environ.pop("ROBOGRAPHICS_STUDIO_INSTANCE", "foreground")
    worker = ThreadPoolExecutor(1)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.do_GET()

        def do_GET(self):
            location = urlsplit(self.path)
            path = location.path
            now = perf_counter()
            hosts = {f"{h}:{self.server.server_port}" for h in ("localhost", "127.0.0.1")}
            if (
                self.headers.get("Host") not in hosts
                or self.headers.get("Sec-Fetch-Site") == "cross-site"
                or (self.command == "POST" and self.headers.get("X-Studio") != "1")
                or ((path in ("/generate", "/cancel")) != (self.command == "POST"))
            ):
                self.send_error(403)
                return
            status = 200
            filename = ""
            download = None
            try:
                params = dict(parse_qsl(location.query, max_num_fields=40))
                if path in ("/generate", "/cancel", "/job", "/episodes", "/sample", "/archive"):
                    if path == "/cancel":
                        library.cancel.set()
                    if path == "/generate":
                        result = library.submit(params)
                    elif path in ("/cancel", "/job"):
                        result = library.info()
                    elif path == "/archive":
                        download = library.path(params)
                        result = None
                    else:
                        result = read(library.path(params), params, metadata=path == "/episodes")
                    if download:
                        data, mime, filename = b"", "application/zip", "episodes.zip"
                    elif isinstance(result, dict):
                        data, mime = json.dumps(result).encode(), "application/json"
                    else:
                        data, mime = _image(result, "PNG"), "image/png"
                elif path in ui:
                    data, mime = ui[path]
                elif path in (
                    "/calibration",
                    "/benchmark",
                    "/catalog",
                    "/scene",
                    "/thumb",
                    "/photo",
                    "/preview",
                    "/inspect",
                    "/png",
                    "/npz",
                    "/clip",
                ):
                    result = worker.submit(studio.request, path, params).result()
                    if isinstance(result, dict):
                        data = json.dumps(result).encode()
                        mime = "application/json"
                    else:
                        data, mime, filename = result
                else:
                    self.send_error(404)
                    return
            except (OSError, ImportError, ValueError, RuntimeError, LookupError, TypeError) as exc:
                data = str(exc).encode()
                status, mime = 400, "text/plain"
            self.send_response(status)
            self.send_header("X-RoboGraphics-Studio", f"{os.getpid()}.{instance}")
            self.send_header("Content-Type", mime)
            self.send_header(
                "Content-Length", str(download.stat().st_size if download else len(data))
            )
            self.send_header("X-Render-Ms", str(round(1000 * (perf_counter() - now))))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
            )
            self.send_header(
                "Cache-Control", "private, max-age=600" if path == "/thumb" else "no-store"
            )
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            try:
                if download:
                    with download.open("rb") as stream:
                        shutil.copyfileobj(stream, self.wfile)
                else:
                    self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    class Local(ThreadingHTTPServer):
        def server_close(self):
            super().server_close()
            worker.shutdown(wait=True, cancel_futures=True)
            library.close()

    return Local(("127.0.0.1", port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", default=8768, type=int)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--dataset",
        action="append",
        type=Path,
        default=[],
        help="Trusted local RoboGraphics episode ZIP",
    )
    parser.add_argument("--replays", type=Path, help="RoboPhysics docs/replays.zip")
    parser.add_argument(
        "--model", type=Path, action="append", default=[], help="Local GLB, glTF, OBJ or STL"
    )
    parser.add_argument(
        "--environment", type=Path, help="Local equirectangular HDR or EXR for photos"
    )
    parser.add_argument("--photo-device", choices=("CPU", "CUDA", "OPTIX"), default="CPU")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--background", action="store_true", help="Start or reuse Studio and return to the shell"
    )
    mode.add_argument("--stop", action="store_true", help="Stop this checkout's background Studio")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    try:
        if args.background or args.stop:
            from .launcher import manage

            if not 1 <= args.port <= 65535:
                parser.error("Choose a port from 1 to 65535")
            manage(args, [v for v in argv if v != "--background"])
            return
        archives = args.dataset or [
            p
            for p in (Path("runs/freiburg-views.zip"), Path("runs/robot-views.zip"))
            if p.is_file()
        ]
        archives = list(
            dict.fromkeys([*archives, *sorted(Path("runs/studio").glob("episodes-*.zip"))])
        )
        with server(
            Studio(
                args.replays or _archive(),
                args.model,
                environment=args.environment,
                device=args.photo_device,
            ),
            args.port,
            archives,
        ) as http:
            url = f"http://127.0.0.1:{http.server_port}/"
            print(f"RoboGraphics Studio  {url}   Ctrl+C to stop", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            http.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError) as e:
        parser.error(str(e))
