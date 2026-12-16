"""Self-contained replay samples and optional fresh physics runs."""

import json
from importlib.resources import files

from .models import cabinet, gripper
from .motion import Motion
from .workbench import workbench

MODELS = {"door": cabinet, "gripper": gripper, "workbench": workbench}
TASKS = {"door": "door", "gripper": "gripper", "workbench": "gripper"}


def demo(name="door", *, simulate=False, actions=None):
    """Return a detailed Rig and Motion. Import RoboPhysics only for fresh trajectories."""
    rig = MODELS[name]()
    task = TASKS[name]
    if simulate or actions is not None:
        from robophysics.viewer import record

        run = record(task, actions)
    else:
        run = json.loads(
            files("robographics").joinpath("data", task + ".json").read_text(encoding="utf8")
        )
    motion = Motion.from_record(run)
    motion.apply(rig, 0)
    return rig, motion
