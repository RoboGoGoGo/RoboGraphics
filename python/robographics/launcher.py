"""Manage a detached local Studio per checkout and port."""

import http.client
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4


def _live(port, *, stopping=False):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", "/")
        response = conn.getresponse()
        identity = response.getheader("X-RoboGraphics-Studio")
        if identity and response.status == 200:
            return identity
        # Studios started before the background launcher have no identity header.
        if response.status == 200 and b"<title>RoboGraphics Studio</title>" in response.read(1024):
            return "foreground"
    except ConnectionRefusedError:
        return None
    except PermissionError as exc:
        raise ValueError(f"Permission denied connecting to localhost on port {port}.") from exc
    except ConnectionResetError:
        # A terminating server can reset an accepted connection before its
        # listening socket closes. Wait for a definitive response or refusal.
        if stopping:
            raise
    except (OSError, http.client.HTTPException):
        pass
    finally:
        conn.close()
    raise ValueError(f"Port {port} is occupied by another service. Choose a different PORT.")


def _start(port, argv, receipt):
    instance = uuid4().hex
    log = receipt.with_suffix(".log")
    with log.open("ab") as stream:
        child = subprocess.Popen(
            [sys.executable, "-m", "robographics", "studio", *argv, "--no-browser"],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "ROBOGRAPHICS_STUDIO_INSTANCE": instance},
        )
    identity = f"{child.pid}.{instance}"
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and child.poll() is None:
            if _live(port) == identity:
                tmp = receipt.with_suffix(".tmp")
                tmp.write_text(identity)
                tmp.replace(receipt)
                return
            time.sleep(0.05)
        raise ValueError(f"Studio could not start on port {port}. See {log}")
    except BaseException:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)
        raise


def _stop(port, live, receipt):
    if live is None:
        receipt.unlink(missing_ok=True)
        print(f"RoboGraphics Studio is already stopped on port {port}.")
        return
    if not receipt.is_file() or receipt.read_text() != live or _live(port) != live:
        raise ValueError("This checkout does not manage that server. No process was stopped.")
    pid, _, instance = live.partition(".")
    if not pid.isdecimal() or int(pid) <= 1 or len(instance) != 32:
        raise ValueError("Invalid Studio identity")
    os.kill(int(pid), signal.SIGTERM)
    for _ in range(100):
        time.sleep(0.05)
        try:
            current = _live(port, stopping=True)
        except ConnectionResetError:
            continue
        if current != live:
            receipt.unlink(missing_ok=True)
            print(f"Stopped RoboGraphics Studio on port {port}.")
            return
    raise ValueError("Studio is still stopping")


def manage(args, argv):
    import fcntl

    folder = Path("runs/studio")
    folder.mkdir(parents=True, exist_ok=True)
    port = args.port
    receipt = folder / f"server-{port}.id"
    url = f"http://127.0.0.1:{port}/"
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        live = _live(port)
        if args.stop:
            _stop(port, live, receipt)
            return
        if live is None:
            _start(port, argv, receipt)
            print(f"Started RoboGraphics Studio at {url}")
        else:
            print(f"RoboGraphics Studio is already running at {url}. Keeping its current settings.")
            if live.endswith("foreground"):
                print(
                    "Press Ctrl+C in the original terminal once to switch to background mode on the next launch."
                )
    if not args.no_browser:
        # Some browser commands wait for a window to close. Keep them off the terminal too.
        subprocess.Popen(
            [sys.executable, "-m", "webbrowser", "-t", url],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
