"""Regenerate bundled trajectories from the stock RoboPhysics demos."""

import json
from pathlib import Path

from robographics.demo import TASKS
from robophysics.viewer import record

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "python" / "robographics" / "data"
    for name in sorted(set(TASKS.values())):
        data = record(name)
        compact = {
            "task": data["task"],
            "hz": data["hz"],
            "aliases": data["aliases"],
            "mesh": [{"name": m["name"]} for m in data["mesh"]],
            "frames": [{"poses": f["poses"], "action": f["action"]} for f in data["frames"]],
        }
        (root / (name + ".json")).write_text(
            json.dumps(compact, separators=(",", ":")) + "\n", encoding="utf8"
        )
