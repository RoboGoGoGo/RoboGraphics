"""Local browser studio. Only the render worker owns native GPU state."""

import argparse
import json
import os
import sys
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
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

from .core import Camera, Frame, Light, Renderer
from .gallery import FEATURES, bindings, featured, recording
from .motion import Motion, Rig, collision_rig
from .photography import GLASS, executable, photograph
from .sensors import sensor_profile
from .viewer import orbit

SCENES = {
    **FEATURES,
    "workbench": (
        "Assembly bench",
        "Watch the jaws close around a ball at the inspection station.",
    ),
    "gripper": ("Parallel gripper", "Watch the jaws close around the free ball."),
    "door": ("Cabinet door", "Follow the probe as it pushes the hinged door open."),
}
SIZES = {"small": (640, 400), "standard": (960, 600), "large": (1600, 1000), "thumb": (240, 150)}
CHANNELS = ("rgb", "depth", "instance", "normal")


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


def _number(params, name, default, lo, hi, integer=False):
    v = (int if integer else float)(params.get(name, default))
    if not lo <= v <= hi:
        raise ValueError(f"Out of range: {name}")
    return v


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
        self.renderer = lru_cache(maxsize=4)(self._renderer)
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
                        self.titles[key] = (
                            Path(name).stem.replace("_", " ").capitalize(),
                            "RoboPhysics replay",
                        )

    def _load(self, key):
        data = None
        if key in ("beam", "cascade"):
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
        if key in self.entries or key in ("beam", "cascade"):
            motion = Motion.from_record(data)
            rig = collision_rig(data, *_fit(_replay_bounds(data, motion)))
        rig.recording = data
        rig.tracking = bindings(rig, motion)
        return rig, motion, rig.scene.light

    def _renderer(self, size):
        return Renderer(*SIZES[size], shadow_size=1024)

    def render(self, p, photo=None):
        key = p.get("scene", "workbench")
        rig, motion, light = self.load(key)
        size = p.get("size", "standard")
        if size not in SIZES or p.get("channel", "rgb") not in CHANNELS:
            raise ValueError("Unknown size or channel")
        renderer = self.renderer(size)
        i = _number(p, "frame", 0, 0, len(motion.frames) - 1, True)
        yaw = np.deg2rad(_number(p, "yaw", 0, -360, 360))
        pitch = np.deg2rad(_number(p, "pitch", 0, -85, 85))
        cam = orbit(rig.camera, yaw, pitch, _number(p, "zoom", 1, 0.3, 4))
        cam = replace(
            cam,
            exposure=2.0 ** _number(p, "exposure", 0, -3, 3),
            fovy=_number(p, "fov", cam.fovy, 12, 95),
        )
        a = np.deg2rad(_number(p, "angle", 0, -180, 180))
        x, y, z = light.direction
        warm = _number(p, "warm", 0, -1, 1)
        rig.scene.light = replace(
            light,
            direction=(x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), z),
            rotation=a,
            intensity=_number(p, "power", light.intensity, 0, 8),
            color=(1.0 + 0.35 * warm, 0.93, 0.84 - 0.42 * warm),
            softness=_number(p, "soft", light.softness, 0, 5),
        )
        if p.get("sensor", "ideal") == "freiburg1-room":
            effects, shutter = self.measured
            batch = shutter.render(
                renderer,
                rig.scene,
                [cam],
                i / motion.hz,
                lambda t: motion.sample(rig, t),
                photo=photo,
            )
            frame = effects.apply(
                Frame(*(a[0] for a in batch)), cam.calibration(*SIZES[size]), seed=i
            )
        elif p.get("sensor", "ideal") == "ideal":
            motion.apply(rig, i)
            frame = renderer.render(rig.scene, cam)
            if photo is not None:
                rgb = photograph(
                    rig.scene, cam, width=renderer.width, height=renderer.height, **photo
                )
                frame = frame._replace(rgb=rgb[0])
        else:
            raise ValueError("Unknown sensor preset")
        return frame, cam

    def request(self, path, p):
        key = p.get("scene", "workbench")
        if path == "/catalog":
            return {
                "items": [[k, v[0]] for k, v in self.titles.items()],
                "photo": bool(executable()),
                "adapter": self.renderer("standard").adapter,
            }
        rig, motion, _ = self.load(key)
        if path == "/scene":
            x, y, z = np.subtract(rig.camera.eye, rig.camera.target)
            return {
                "azimuth": np.degrees(np.arctan2(y, x)),
                "elevation": np.degrees(np.arctan2(z, np.hypot(x, y))),
                "name": self.titles[key][0],
                "instruction": self.titles[key][1],
                "hz": motion.hz,
                "frames": len(motion.frames),
                "fov": rig.camera.fovy,
                "parts": rig.scene.part_count,
                "triangles": rig.scene.triangle_count,
            }
        channel = p.get("channel", "rgb")
        if path == "/clip":
            return self.clip(p, motion)
        if path == "/thumb":
            p = {"scene": key, "size": "thumb", "frame": len(motion.frames) // 3}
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
        frame, cam = self.render(p)
        h, w = frame.depth.shape
        if path == "/inspect":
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
        if path == "/npz":
            buf = BytesIO()
            cal = cam.calibration(w, h)
            np.savez_compressed(
                buf,
                rgb=frame.rgb,
                depth_m=frame.depth,
                instance=frame.instance,
                normal=frame.normal,
                K=cal["K"],
                camera_to_world_cv=cal["camera_to_world_cv"],
                time_s=int(p.get("frame", 0)) / motion.hz,
                settings=json.dumps(p),
            )
            return buf.getvalue(), "application/octet-stream", "frame.npz"
        rgb = display(frame, channel, cam)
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
                SIZES[p.get("size", "standard")],
                fps=motion.hz,
                codec="libx264",
                quality=8,
                macro_block_size=1,
                ffmpeg_log_level="error",
            )
            writer.send(None)
            try:
                for i in range(len(motion.frames)):
                    frame, cam = self.render(dict(p, frame=i))
                    writer.send(display(frame, p.get("channel", "rgb"), cam).tobytes())
            finally:
                writer.close()
            return out.read_bytes(), "video/mp4", "scene.mp4"


def server(studio, port):
    instance = os.environ.pop("ROBOGRAPHICS_STUDIO_INSTANCE", "foreground")
    worker = ThreadPoolExecutor(1)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            location = urlsplit(self.path)
            path = location.path
            now = perf_counter()
            hosts = {f"{h}:{self.server.server_port}" for h in ("localhost", "127.0.0.1")}
            if (
                self.headers.get("Host") not in hosts
                or self.headers.get("Sec-Fetch-Site") == "cross-site"
            ):
                self.send_error(403)
                return
            status = 200
            filename = ""
            try:
                if path in ("/", "/studio.css", "/studio.js"):
                    name = path[1:] or "index.html"
                    data = files("robographics").joinpath("studio_data", name).read_bytes()
                    mime = {
                        "index.html": "text/html",
                        "studio.css": "text/css",
                        "studio.js": "text/javascript",
                    }[name]
                elif path in (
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
                    params = dict(parse_qsl(location.query, max_num_fields=32))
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
            self.send_header("Content-Length", str(len(data)))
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
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    class Local(ThreadingHTTPServer):
        def server_close(self):
            super().server_close()
            worker.shutdown(wait=True, cancel_futures=True)

    return Local(("127.0.0.1", port), Handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", default=8768, type=int)
    parser.add_argument("--no-browser", action="store_true")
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
        with server(
            Studio(
                args.replays or _archive(),
                args.model,
                environment=args.environment,
                device=args.photo_device,
            ),
            args.port,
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
