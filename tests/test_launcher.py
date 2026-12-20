"""Check prompt return and server ownership without needing a display or rendering."""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import robographics
from robographics.launcher import _live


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
