"""Self-contained visual environments around recorded robot trajectories."""

import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .core import Camera, Light, Material, Mesh, pose
from .demo import MODELS
from .models import ALLOY, BLACK, BRASS, INK, IVORY, OAK, ORANGE, RUBBER, STEEL
from .motion import Motion, Rig
from .shapes import box, cylinder, sphere

FEATURES = {
    "warehouse": ("Warehouse transfer", "Move the left relay to the right target."),
    "team_push": (
        "Shared crate push",
        "Two walking dogs push the same 3 kg crate. Compare the turn with one gait disabled.",
    ),
    "solo_push": (
        "One dog pushing",
        "The second dog holds its stance. Inspect the resulting crate yaw.",
    ),
    "team_lift": (
        "Cooperative lift",
        "Two independently driven pads share a free crate. Inspect both contact wrenches.",
    ),
    "stairs": ("Stair approach", "A 12-axis dog takes a lateral push and steps up 12 mm risers."),
    "kitchen": ("Kitchen pickup", "Lift the orange with the vacuum cup."),
    "parallel": (
        "Twin picking cells",
        "Two independent SCARAs replay the strong and weak grips together.",
    ),
    "pack": ("Quadruped lanes", "Eight independent 12-joint dogs on flat ground · 1 kHz physics"),
    "weak": ("Missed grasp", "Same transfer with only 0.05 N per jaw."),
    "cascade": ("Water channel", "Follow the stream as it flows over two rocks."),
    "beam": ("Flexible beam", "Bend the tip of a deformable beam."),
}
SOURCE = {"kitchen": "curved_pick", "workbench": "gripper"}
ARCHIVE = Path(__file__).with_name("data") / "gallery.zip"


PACK = ARCHIVE.with_name("pack.zip")


def recording(key):
    if key in ("team_lift", "stairs", "team_push", "solo_push"):
        with ZipFile(ARCHIVE.with_name("interactions.zip")) as z:
            return json.loads(z.read(key + ".json"))
    if key == "pack":
        with ZipFile(PACK) as z:
            return json.loads(z.read("pack.json"))
    if key == "parallel":
        return paired_cells(recording("warehouse"), recording("weak"))
    with ZipFile(ARCHIVE) as z:
        return json.loads(z.read(SOURCE.get(key, key) + ".json"))


def paired_cells(a, b):
    """Place independent recordings side by side. Preserve every effort in tick order."""
    width = len(a["names"])

    def combine(left, right):
        return [
            v
            for i in range(0, len(left), width)
            for v in left[i : i + width] + right[i : i + width]
        ]

    for key in ("actions", "names", "units", "high", "low"):
        if key in ("actions", "names"):
            a[key] = combine(["A." + v for v in a[key]], ["B." + v for v in b[key]])
        else:
            a[key] = combine(a[key], b[key])
    a["mesh"].extend({"name": "B." + v["name"]} for v in b["mesh"])
    for f, g in zip(a["frames"], b["frames"], strict=True):
        if f["time"] != g["time"]:
            raise ValueError("Mismatched camera times")
        f["poses"].extend([[row[0] + 1.5, *row[1:]] for row in g["poses"]])
        f["state"] += g["state"]
        if f["action"] is not None:
            f["action"] = combine(f["action"], g["action"])
        f["success"] = f["success"] and g["success"]
        f["reward"] = float(f["success"])
    a["instruction"] = "Transfer the left relay in each cell to its right target."
    a["task"] = "parallel-transfer"
    a["source"] = {
        "cells": [a["source"], b["source"]],
        "control_hz": 250,
        "joints": a["names"],
        "command_order": "tick, cell, joint",
        "reward": "both trials pass",
        "offset_m": [1.5, 0, 0],
    }
    return a


def _yaw(angle):
    a, b = np.cos(angle), np.sin(angle)
    return [[a, -b, 0], [b, a, 0], [0, 0, 1]]


@lru_cache(maxsize=256)
def _mesh(index, archive):
    with ZipFile(archive) as z:
        rows = np.frombuffer(z.read(f"{index}.mesh"), "<f4").reshape(-1, 6)
    return Mesh(rows[:, :3], np.arange(len(rows)).reshape(-1, 3), rows[:, 3:])


class Dressing:
    def __init__(self, rig):
        self.rig = rig
        self.box = lru_cache(None)(box)
        self.tube = lru_cache(None)(cylinder)

    def add(self, name, mesh, paint, t, parent=None):
        rig = self.rig
        ident = rig.labels.setdefault(name, len(rig.labels) + 1)
        rig.add(mesh, paint, t, instance=ident, parent=parent)

    def block(self, name, m, xyz, size, r=0, parent=None, angle=0):
        self.add(name, self.box(size, r), m, pose(xyz, _yaw(angle)), parent)

    def round(self, name, m, xyz, r, h, parent=None):
        self.add(name, self.tube(r, h, min(0.0015, h * 0.2, r * 0.2)), m, pose(xyz), parent)

    def asset(self, key, xyz=(0, 0, 0), angle=0, *, live=False, instance=None, prefix=""):
        archive = PACK if key == "dog" else ARCHIVE
        with ZipFile(archive) as z:
            data = json.loads(z.read(key + ".json"))
        root = pose(xyz, _yaw(angle))
        for link, index, mat, local in data["pieces"]:
            link = prefix + link
            self.add(
                instance or link,
                _mesh(index, archive),
                Material(*mat),
                root @ local,
                link if live else None,
            )


def kitchen():
    rig = Rig(
        Camera((0.35, -0.81, 0.36), (0, 0.04, 0.128), fovy=35),
        Light((-0.62, -0.36, 1), (0, 0.06, 0.08), 0.69, 3.2),
    )
    b = Dressing(rig)
    green = Material((65, 111, 99), 0.48)
    stone = Material((216, 207, 183), 0.52, 0, "stone")
    b.block("counter", stone, (0, 0, -0.045), (2.4, 1.02, 0.05), 0.007)
    b.block("island", green, (0, 0, -0.485), (2.34, 0.96, 0.83), 0.012)
    b.block("board", OAK, (0, -0.008, -0.01), (0.36, 0.236, 0.02), 0.006)
    for x in [-0.125, 0.125]:
        b.block("board", Material((112, 66, 35)), (x, -0.008, 0.0001), (0.006, 0.231, 0.0002))
    b.block("wall", IVORY, (0, 0.51, 0.5), (3, 0.04, 3))
    for i in range(-8, 9):
        for j in range(9):
            tile = Material((172 + 7 * ((i + 2 * j) % 4), 201, 191), 0.23)
            b.block(
                "backsplash",
                tile,
                (i * 0.126 + (j % 2) * 0.063, 0.483, 0.03 + j * 0.063),
                (0.124, 0.011, 0.061),
                0.002,
            )
    for i in range(-3, 4):
        x = i * 0.322
        b.block("cupboards", green, (x, 0.339, 0.757), (0.32, 0.29, 0.55), 0.004)
        b.block("cupboards", BRASS, (x - 0.115, 0.185, 0.594), (0.009, 0.018, 0.13), 0.004)
    b.block("shelf", OAK, (-0.34, 0.413, 0.234), (0.89, 0.15, 0.018), 0.003)
    for n, x, y, z, a in [
        ("electric_kettle", -0.417, 0.225, -0.02, 0.38),
        ("stoneware_diner_mug", -0.28, 0.06, -0.02, 0.37),
        ("slot_toaster", 0.43, 0.287, -0.02, -0.24),
        ("olive_oil", -0.215, 0.36, -0.02, 0.12),
        ("mill", -0.135, 0.313, -0.02, 0),
        ("honey_jar", 0.193, 0.27, -0.02, 0.25),
        ("rice_bowl", 0.32, 0.012, -0.02, 0),
        ("milk_bottle", -0.375, 0.399, 0.243, 0),
        ("tea_box", -0.23, 0.399, 0.243, 0),
        ("coffee_tin", -0.067, 0.399, 0.243, 0.05),
        ("pepper_jar", 0.04, 0.399, 0.243, 0),
    ]:
        b.asset(n, (x, y, z), a)
    fruit = Material((244, 97, 9), 0.52, 0, "stone", 0.32)
    citrus = sphere(0.03, 48)
    b.add("orange", citrus, fruit, pose(), "parcel.body")
    for i, (x, y, z) in enumerate(
        [
            (-0.126, 0.042, 0.03),
            (-0.063, 0.078, 0.03),
            (0.32, 0.015, 0.039),
            (0.071, 0.052, 0.03),
            (0.118, -0.046, 0.03),
        ]
    ):
        b.add(
            f"fruit.{i}", citrus, fruit if i % 2 else Material((191, 48, 25), 0.3), pose((x, y, z))
        )
    # The suction face touches the recorded sphere 16 mm below the probe origin.
    b.block("gantry", INK, (0, 0.222, 0.173), (0.078, 0.076, 0.386), 0.008)
    b.block("gantry", ALLOY, (0, 0.178, 0.213), (0.055, 0.015, 0.30), 0.003)
    for x in [-0.018, 0.018]:
        b.block("gantry", BLACK, (x, 0.168, 0.216), (0.004, 0.006, 0.27))
    b.block("gantry", IVORY, (0, 0.091, 0.33), (0.079, 0.235, 0.07), 0.009)
    b.block("gantry", INK, (0, 0, 0.33), (0.088, 0.085, 0.088), 0.009)
    b.round("gantry", ALLOY, (0, 0, 0.267), 0.022, 0.05)
    for mat, z, r, h in [
        (RUBBER, -0.013, 0.015, 0.006),
        (INK, -0.006, 0.012, 0.008),
        (BLACK, 0.001, 0.012, 0.006),
        (STEEL, 0.012, 0.009, 0.018),
        (BRASS, 0.024, 0.012, 0.008),
        (INK, 0.043, 0.021, 0.033),
        (IVORY, 0.071, 0.023, 0.029),
        (ORANGE, 0.088, 0.024, 0.005),
        (STEEL, 0.155, 0.009, 0.137),
    ]:
        b.round("suction cup", mat, (0, 0, z), r, h, "probe.0")
    b.block("camera", BLACK, (0, -0.049, 0.07), (0.034, 0.061, 0.022), 0.004, "probe.0")
    b.round("camera", STEEL, (0, -0.072, 0.055), 0.009, 0.01, "probe.0")
    return rig


def warehouse(run):
    rig = Rig(
        Camera((0.75, -1.62, 1.49), (0.045, 0.018, 1.075), fovy=34),
        Light((-0.55, -0.73, 1), (0, 0, 0.93), 1.9, 3.2),
    )
    b = Dressing(rig)
    b.asset("bench")
    for key in ("scara_pick_robot", "left", "right"):
        b.asset(key, live=True)
    cells = run["source"].get("cells", [run["source"]])
    for i, xy in enumerate(cells[0]["targets"].values()):
        b.block(
            "target " + str(i + 1), INK if i == 0 else ORANGE, (*xy, 0.7602), (0.084, 0.086, 0.0004)
        )
        b.block("target " + str(i + 1), IVORY, (*xy, 0.7605), (0.069, 0.071, 0.0003))
    steel = Material((59, 77, 91), 0.38, 0.47, "brushed")
    safety = Material((246, 159, 32))
    b.block("floor", Material((96, 115, 122), 0.6, 0, "stone"), (0, 0, -0.031), (20, 20, 0.06))
    b.block("wall", Material((180, 199, 201)), (0, 2.15, 1), (10, 0.15, 8))
    for x in (-0.8, 0.8):
        b.block("aisle", safety, (x, -0.25, 0.001), (0.047, 4, 0.002))
    for i in range(-5, 6):
        x = i * 0.828
        for y in (1.16, 1.86):
            b.block("racks", steel, (x - 0.414, y, 1.5), (0.045, 0.055, 3), 0.003)
            for j in range(5):
                b.block("racks", ORANGE, (x, y, 0.21 + 0.56 * j), (0.815, 0.05, 0.066), 0.003)
        for j in range(5):
            h = 0.25 + 0.56 * j
            b.block("racks", ALLOY, (x, 1.5, h - 0.008), (0.824, 0.683, 0.016))
            for s in [-1, 1]:
                if (i * j + 3 * s) % 11 == 0:
                    continue
                xx = x + s * 0.192
                m = Material(
                    [(181, 139, 91), (195, 151, 100), (151, 106, 66), (202, 162, 118)][
                        (i + j + s) % 4
                    ]
                )
                name = f"case.{i}.{j}.{s}"
                height = [0.235, 0.36, 0.415][(i + j + s) % 3]
                b.block(name, m, (xx, 1.48, h + height / 2), (0.34, 0.526, height), 0.004)
                b.block(name, OAK, (xx, 1.48, h + height / 2), (0.053, 0.528, height + 0.002))
                b.block(name, IVORY, (xx + 0.078, 1.214, h + 0.09), (0.086, 0.003, 0.062))
                for dx in (0, 0.01, 0.014, 0.023, 0.03):
                    b.block(name, BLACK, (xx + 0.056 + dx, 1.211, h + 0.094), (0.003, 0.002, 0.033))
    # Adjacent stations are idle visual context, independent of the scored trial.
    for j, x in enumerate((-1.5, 1.5)):
        b.asset("bench", (x, 0, 0), instance=f"station.{j}")
        if j == 1 and len(cells) == 2:
            rig.camera = Camera((1.13, -3.32, 1.93), (0.75, 0, 1.09), fovy=33)
            rig.scene.light = Light((-0.55, -0.73, 1), (0.75, 0, 1), 2.6, 3.2)
            for key in ("scara_pick_robot", "left", "right"):
                b.asset(key, prefix="B.", live=True)
            for i, xy in enumerate(cells[1]["targets"].values()):
                b.block(
                    f"B.target {i + 1}",
                    INK if i == 0 else ORANGE,
                    (xy[0] + x, xy[1], 0.7602),
                    (0.084, 0.086, 0.0004),
                )
        else:
            b.asset("scara_pick_robot", (x, 0, 0.76), instance=f"idle arm.{j}")
    for i in range(3):
        y = -0.23 + 0.205 * i
        name = f"bin.{i}"
        m = [INK, ORANGE, steel][i]
        b.block(name, m, (-0.498, y, 0.768), (0.226, 0.175, 0.016), 0.005)
        for sign in [-1, 1]:
            b.block(name, m, (-0.498 + sign * 0.11, y, 0.813), (0.01, 0.175, 0.092), 0.003)
            b.block(name, m, (-0.498, y + sign * 0.083, 0.813), (0.218, 0.01, 0.092), 0.003)
        b.block(name, IVORY, (-0.498, y - 0.09, 0.82), (0.09, 0.003, 0.036))
        for k in range(5):
            b.round(name, ALLOY, (-0.566 + 0.034 * k, y, 0.8), 0.015, 0.05)
    for i in range(7):
        x = 0.475
        b.block("conveyor", steel, (x, -0.24 + 0.077 * i, 0.788), (0.25, 0.069, 0.048), 0.006)
    for x in (0.337, 0.613):
        b.block("conveyor", ORANGE, (x, 0, 0.797), (0.025, 0.57, 0.083), 0.004)
    b.block("parcel", Material((197, 145, 87)), (0.474, 0.124, 0.882), (0.18, 0.217, 0.14), 0.004)
    b.block("parcel", OAK, (0.474, 0.124, 0.882), (0.03, 0.219, 0.142))
    return rig


def cooperative():
    rig = Rig(
        Camera((0.19, -0.60, 0.303), (0, 0, 0.086), fovy=28),
        Light((-0.44, -0.75, 1.0), (0, 0, 0.08), 0.32, 3.4),
    )
    d = Dressing(rig)
    d.block("table", BLACK, (0, 0, -0.029), (18, 18, 0.04))
    d.block("platen", ALLOY, (0, 0, -0.005), (0.45, 0.28, 0.01), 0.003)
    for y in (-0.103, 0.103):
        d.block("guide marks", IVORY, (0, y, 0.0001), (0.36, 0.002, 0.0002))
        for k in range(-8, 9):
            d.block(
                "guide marks",
                ORANGE if not k else IVORY,
                (0.02 * k, y - 0.005, 0.00016),
                (0.001, 0.011 if not k % 4 else 0.005, 0.0002),
            )
    for i, sign in enumerate((-1, 1)):
        label = ("left", "right")[i]
        stem = sign * 0.151
        parent = f"probe.{i}"
        d.block(label + " base", INK, (stem, 0.032, 0.006), (0.071, 0.104, 0.012), 0.003)
        d.block(label + " column", BLACK, (stem, 0.057, 0.105), (0.052, 0.033, 0.19), 0.004)
        d.block(label + " cap", IVORY, (stem, 0.057, 0.206), (0.054, 0.035, 0.015), 0.003)
        for dx in (-0.015, 0.015):
            d.round(label + " rail", STEEL, (stem + dx, 0.035, 0.108), 0.005, 0.194)
            d.round(label + " bolt", STEEL, (stem + dx, -0.011, 0.013), 0.004, 0.002)
        d.add(label + " pad", sphere(0.012), RUBBER, pose(), parent)
        d.block(label + " finger", STEEL, (-0.044, 0, 0), (0.073, 0.014, 0.015), 0.002, parent)
        d.block(label + " actuator", INK, (-0.092, 0, 0), (0.075, 0.044, 0.039), 0.004, parent)
        d.block(label + " cover", IVORY, (-0.096, 0, 0), (0.052, 0.048, 0.041), 0.004, parent)
        d.block(
            label + " indicator", ORANGE, (-0.080, 0, 0.021), (0.006, 0.028, 0.0015), 0.0005, parent
        )
        d.block(
            label + " guide",
            BLACK,
            (-0.091, -sign * 0.027, 0),
            (0.068, 0.014, 0.025),
            0.002,
            parent,
        )
    d.block("crate", ORANGE, (0, 0, 0), (0.076, 0.06, 0.072), 0.002, "crate.body")
    d.block("crate", IVORY, (0, -0.0302, 0.004), (0.052, 0.0004, 0.03), parent="crate.body")
    for j in range(11):
        d.block(
            "crate",
            BLACK,
            ((j - 5) * 0.004, -0.0305, 0.005),
            (0.001 if j % 3 else 0.002, 0.0002, 0.018),
            parent="crate.body",
        )
    for z in (-0.028, 0.028):
        d.block("crate", BRASS, (0, -0.0301, z), (0.07, 0.0005, 0.002), parent="crate.body")
    return rig


def push_pair():
    rig = Rig(
        Camera((1.94, 1.26, 1.72), (0, -0.38, 0.24), fovy=35),
        Light((0.35, 0.75, 1.0), (0, -0.4, 0.2), 1.65, 3.4),
    )
    b = Dressing(rig)
    b.block("ground", BLACK, (0, 0, -0.035), (40, 40, 0.05))
    b.block(
        "platform",
        Material((145, 163, 169), 0.75, 0, "rubber"),
        (0, -0.38, -0.012),
        (2.5, 2.8, 0.024),
        0.003,
    )
    for k in ("left", "right"):
        b.asset("dog", live=True, prefix=k + ".")
        for x in (-0.055, 0.0, 0.055):
            b.add(k + " bumper", sphere(0.04), RUBBER, pose((x, -0.286, 0.432)), k + ".base")
    for i in range(-2, 13):
        for x in (-0.94, 0.94):
            b.block(
                "distance marks",
                ORANGE if i == 8 else IVORY,
                (x, -0.03 - i * 0.10, 0.0002),
                (0.18 if i == 8 else 0.08, 0.011, 0.0004),
            )
    for x in (-0.78, 0.78):
        b.block("sidelines", IVORY, (x, -0.38, 0.0002), (0.009, 2.68, 0.0004))
    b.block("crate", INK, (0, 0, 0), (1.16, 0.34, 0.48), 0.009, "crate")
    for x in (-0.47, 0.47):
        b.block("crate", BRASS, (x, 0, 0), (0.042, 0.343, 0.483), 0.002, "crate")
    for x in (-0.30, 0.0, 0.30):
        for sign in (-1, 1):
            b.block(
                "crate",
                IVORY,
                (x + sign * 0.036, 0, 0.241),
                (0.018, 0.119, 0.002),
                parent="crate",
                angle=-sign * 0.7,
            )
    return rig


def staircase():
    rig = Rig(
        Camera((1.65, -1.33, 1.09), (0, -0.21, 0.265), fovy=31),
        Light((-0.4, -0.65, 1), (0, -0.3, 0.2), 1.5, 3.25),
    )
    b = Dressing(rig)
    b.asset("dog", live=True)
    b.block("ground", BLACK, (0, 0, -0.045), (40, 40, 0.08))
    b.block(
        "lane",
        Material((151, 166, 170), 0.72, 0, "rubber"),
        (0, -0.2, -0.012),
        (1.4, 2.6, 0.024),
        0.003,
    )
    for i in range(5):
        h = (i + 1) * 0.012
        y = -0.36 - (i + 0.5) * 0.18
        b.block(
            f"tread {i + 1}", INK if i % 2 == 0 else ALLOY, (0, y, h / 2), (1.4, 0.18, h), 0.001
        )
        b.block(f"edge {i + 1}", ORANGE, (0, y + 0.081, h + 0.0002), (1.398, 0.012, 0.0004))
    for x in (-0.59, 0.59):
        b.block("sideline", IVORY, (x, 0.20, 0.0003), (0.012, 1.1, 0.0006))
        for i in range(10):
            b.block("distance marks", INK, (x - 0.04, 0.6 - 0.1 * i, 0.0003), (0.04, 0.006, 0.0006))
    return rig


def quadrupeds():
    rig = Rig(
        Camera((2.92, -5.12, 3.05), (0, -0.15, 0.23), fovy=36),
        Light((-0.55, -0.73, 1), (0, 0, 0), 3.4, 3.2),
    )
    b = Dressing(rig)
    b.block("floor", INK, (0, 0, -0.052), (55, 55, 0.05))
    lane = Material((125, 153, 158), 0.7, 0, "rubber")
    for i in range(8):
        x, y = (i % 4 - 1.5) * 1.15, (i // 4 - 0.5) * 1.55
        b.asset("dog", live=True, prefix=f"{i}.")
        b.block(f"lane {i + 1}", lane, (x, y, -0.015), (1.135, 1.535, 0.03), 0.008)
        for k in range(-3, 4):
            b.block(
                "distance marks",
                ALLOY if k else ORANGE,
                (x - 0.49, y + 0.20 * k, 0.0002),
                (0.085, 0.018, 0.0004),
            )
    return rig


def featured(key):
    run = recording(key)
    if key == "kitchen":
        rig = kitchen()
    elif key == "pack":
        rig = quadrupeds()
    elif key == "team_lift":
        rig = cooperative()
    elif key in ("team_push", "solo_push"):
        rig = push_pair()
    elif key == "stairs":
        rig = staircase()
    elif key in ("warehouse", "weak", "parallel"):
        rig = warehouse(run)
    else:
        rig = MODELS[key]()
        rig.labels = (
            {"panel": 1, "probe": 2, "case": 3, "base": 4}
            if key == "door"
            else {"left jaw": 1, "right jaw": 2, "ball": 3, "support": 4}
        )
    motion = Motion.from_record(run)
    motion.apply(rig, 0)
    return rig, motion, run


def bindings(rig, motion):
    """Identify the recorded link of each visual part. Static scenery uses identity."""
    parents = {id(t): name for name, group in rig._groups.items() for t, _ in group}
    result = {}
    for parts in rig.scene._parts.values():
        for matrix, paint in parts:
            ident = paint[3]
            result[ident] = parents.get(id(matrix))
    if motion.vertices:
        for frame in motion.vertices[:1]:
            for name in frame:
                result.pop(rig.labels.get(name), None)
    return result
