"""Check prompt return and server ownership without needing a display or rendering."""

import os
import socket
import subprocess
import sys
from http.client import HTTPConnection, RemoteDisconnected
from pathlib import Path
from threading import Thread

import pytest
import robographics
from robographics import launcher, studio
from robographics.launcher import _live


def test_ui_stays_with_running_server(tmp_path, monkeypatch):
    assets = tmp_path / "studio_data"
    assets.mkdir()
    monkeypatch.setattr(studio, "files", lambda package: tmp_path)
    routes = {"/": "index.html", "/studio.js": "studio.js", "/studio.css": "studio.css"}
    for filename in routes.values():
        (assets / filename).write_text("initial " + filename)
    for expected in ("initial ", "updated "):
        with studio.server(None, 0) as server:
            for filename in routes.values():
                (assets / filename).write_text("updated " + filename)
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                for path, filename in routes.items():
                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
                    try:
                        conn.request("GET", path)
                        reply = conn.getresponse()
                        assert reply.status == 200
                        assert reply.read().decode() == expected + filename
                    finally:
                        conn.close()
            finally:
                server.shutdown()
                thread.join()


def test_stop_waits_for_socket_close(tmp_path, monkeypatch):
    identity = "1234." + "a" * 32
    receipt = tmp_path / "server.id"
    receipt.write_text(identity)
    attempts = iter([None, RemoteDisconnected(), ConnectionRefusedError()])

    def request(self, method, path):
        error = next(attempts)
        if error:
            raise error

    class Response:
        status = 200

        def getheader(self, key):
            return identity

    monkeypatch.setattr(HTTPConnection, "request", request)
    monkeypatch.setattr(HTTPConnection, "getresponse", lambda self: Response())
    monkeypatch.setattr(launcher.os, "kill", lambda pid, sig: None)
    launcher._stop(8768, identity, receipt)
    assert not receipt.exists()
    assert not list(attempts)


@pytest.mark.skipif(os.name != "posix", reason="Unix background launcher")
def test_detached_studio(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    other = tmp_path / "another-checkout"
    other.mkdir()
    env = {**os.environ, "PYTHONPATH": str(Path(robographics.__file__).resolve().parents[1])}

    def call(mode, folder=tmp_path):
        # Reading to EOF also checks that the detached server closed the shell's pipes.
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "robographics",
                "studio",
                mode,
                "--no-browser",
                "--port",
                str(port),
            ],
            cwd=folder,
            env=env,
            timeout=12,
            text=True,
            capture_output=True,
            check=False,
        )

    started = call("--background")
    assert started.returncode == 0, started.stderr
    try:
        live = _live(port)
        assert live and not live.endswith("foreground")
        assert call("--background").returncode == 0
        assert _live(port) == live
        assert call("--stop", other).returncode != 0
        assert _live(port) == live
    finally:
        result = call("--stop")
        assert result.returncode == 0, result.stderr
    assert _live(port) is None
    assert call("--stop").returncode == 0
