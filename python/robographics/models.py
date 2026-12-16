"""Original metric models for the stock RoboPhysics bench experiments.

Only the panel, spherical probe, jaw pads and ball represent contact surfaces.
Housing, actuator details and fasteners are visual parts.
"""

from functools import lru_cache

import numpy as np

from .core import Camera, Light, Material, pose
from .motion import Rig
from .shapes import box, cylinder, sphere

BLACK = Material((41, 47, 52), 0.38, 0.56)
RUBBER = Material((34, 37, 40), 0.79)
STEEL = Material((187, 195, 199), 0.34, 0.92, "brushed")
ALLOY = Material((105, 123, 132), 0.43, 0.71, "brushed")
BRASS = Material((213, 153, 79), 0.29, 0.91, "brushed")
IVORY = Material((225, 219, 207), 0.32, 0.14)
OAK = Material((176, 112, 60), 0.55, 0, "oak")
RAIL = Material((188, 126, 73), 0.52, 0, "oak_cross")
INK = Material((19, 70, 77), 0.31, 0.28)
ORANGE = Material((227, 90, 21), 0.39, 0.12)
Y = ((1, 0, 0), (0, 0, 1), (0, -1, 0))
X = ((0, 0, 1), (1, 0, 0), (0, 1, 0))


class _Builder:
    """Dimensioned stock in millimetres. Identical pieces share vertex buffers."""

    def __init__(self, rig):
        self.rig = rig
        self.block = lru_cache(None)(box)
        self.tube = lru_cache(None)(cylinder)

    def part(self, id, parent=None):
        def place(material, center, size, bevel=0, axis=None):
            if len(size) == 3:
                mesh = self.block(tuple(x * 0.001 for x in size), bevel * 0.001)
            else:
                mesh = self.tube(size[0] * 0.001, size[1] * 0.001, bevel * 0.001)
            self.rig.add(
                mesh, material, pose(np.array(center) * 0.001, axis), instance=id, parent=parent
            )

        return place


def cabinet():
    """220 × 180 mm door, hinge axis at the origin, probe on a 160 mm rotary arm."""
    rig = Rig(
        Camera((0.44, 0.645, 0.365), (0.104, 0.033, 0.088), fovy=29),
        Light((0.77, 0.46, 1), (0.11, 0, 0.08), 0.36, 3.05),
    )
    b = _Builder(rig)
    case = b.part(3)
    case(INK, (110, -135, 100), (247, 10, 203), 2)
    for x in (-9, 229):
        case(INK, (x, -65, 100), (14, 146, 190), 1.6)
    for z in (0, 200):
        case(INK, (110, -67, z), (252, 154, 13), 2)
        case(BRASS, (110, 9.7, z), (249, 0.8, 1.4), 0.25)
    for x in (8, 212):
        for y in (-117, -8):
            case(RUBBER, (x, y, -11), (10, 9), 1.2)
            case(STEEL, (x, y, -8), (10.3, 1.8), 0.3)
    # Instrument housing and ventilation grille recessed inside the cabinet.
    case(ALLOY, (110, -122, 101), (207, 14, 155), 3)
    for z in (42, 48, 54, 60, 66, 72, 78, 133, 139, 145, 151, 157):
        for x in (42, 110, 178):
            case(BLACK, (x, -114.7, z), (51, 1.5, 2.6), 0.65)
    for x in (15, 205):
        for z in (34, 169):
            case(STEEL, (x, -114, z), (3.6, 2.4), 0.6, Y)
            case(BLACK, (x, -112.7, z), (4.7, 0.45, 0.78), 0.14)
    # Framed panel with continuous vertical grain and cross grain on the rails.
    leaf = b.part(1, "gate.panel")
    leaf(OAK, (110, -2, 100), (220, 16, 180), 1.6)
    for x in (11, 209):
        leaf(OAK, (x, 7, 100), (22, 6, 180), 1)
    for z in (21, 179):
        leaf(RAIL, (110, 7, z), (176, 6, 22), 1)
    leaf(BLACK, (110, 6, 100), (175, 1, 135), 0.45)
    leaf(OAK, (110, 6.9, 100), (170, 3.5, 130), 1.35)
    for x in (24, 196):
        leaf(RAIL, (x, 7, 100), (3, 3, 135), 0.7)
    for z in (34, 166):
        leaf(RAIL, (110, 7, z), (169, 3, 3), 0.7)
    # The pull belongs to the leaf. Its geometry never enters the contact solver.
    for z in (59, 141):
        leaf(BLACK, (204, 12, z), (7, 4), 0.8, Y)
        leaf(BRASS, (204, 16, z), (4, 6), 0.5, Y)
        leaf(BLACK, (204, 24, z), (3.7, 14), 0.6, Y)
    leaf(BLACK, (204, 30, 100), (4.9, 98), 1.1)
    for z in (51, 149):
        leaf(BRASS, (204, 30, z), (4.7, 2.4), 0.5)
    for z in (40, 160):
        case(BRASS, (0, 0, z), (5.5, 34), 0.65)
        for dz in (-10, 10):
            leaf(BLACK, (0, 0, z + dz), (6.1, 11), 0.6)
        leaf(BRASS, (8, 10.4, z), (15, 1.9, 27), 0.65)
        for dz in (-8, 8):
            leaf(BLACK, (11, 11.5, z + dz), (2.2, 1.6), 0.35, Y)
            leaf(STEEL, (11, 12.35, z + dz), (2.7, 0.25, 0.52), 0.08)
    drive = b.part(2, "probe.0")
    drive(BLACK, (0, -21, 0), (28, 42, 31), 3)
    drive(ALLOY, (80, -26, 0), (147, 16, 19), 2)
    drive(ORANGE, (80, -18, 0), (121, 1.4, 5), 0.55)
    drive(ALLOY, (151, -17, 0), (16, 26, 17), 2)
    for x in (23, 137):
        drive(STEEL, (x, -26, 10), (4, 2), 0.6)
    rig.add(sphere(0.02), ORANGE, pose((0.16, 0, 0)), instance=2, parent="probe.0")
    stage = b.part(4)
    stage(Material((115, 118, 116), 0.74, 0, "stone"), (0, 0, -36), (20000, 20000, 41), 2)
    return rig


def gripper(*, ground=True):
    """Parallel jaws move along X. The inner faces start at ±60 mm."""
    rig = Rig(
        Camera((0.178, -0.29, 0.18), (0, 0, 0.020), fovy=30),
        Light((-0.78, 0.58, 1), (0, 0, 0.026), 0.18, 3.1),
    )
    b = _Builder(rig)
    stage = b.part(4)
    if ground:
        stage(Material((60, 70, 79), 0.7, 0.12, "stone"), (0, 0, -30), (2000, 2000, 20))
    stage(INK, (0, 0, -11), (204, 115, 18), 3)
    stage(ALLOY, (0, 0, -2), (195, 92, 4), 1.1)
    for y in (-26, 26):
        stage(BLACK, (0, y, 0), (174, 8, 0.4), 0.14)
        stage(STEEL, (0, y, 0.95), (2, 174), 0.3, X)
    for x in (-90, 90):
        for y in (-38, 38):
            stage(STEEL, (x, y, 0.4), (4, 1.7), 0.4)
            stage(BLACK, (x, y, 1.4), (2.2, 0.6), 0.15)
    for x in range(-80, 81, 5):
        stage(IVORY, (x, -50, -1.85), (0.48, 6 if x % 20 == 0 else 3, 0.4), 0.09)
    for i, s in enumerate((-1, 1)):
        jaw = b.part(i + 1, ["jaws.left", "jaws.right"][i])
        jaw(RUBBER, (s * 61.5, 0, 33), (3, 70, 60), 0.8)
        jaw(STEEL, (s * 65, 0, 33), (4, 70, 60), 1.0)
        jaw(IVORY, (s * 70, 0, 33), (8, 69, 59), 1.4)
        jaw(INK, (s * 75, 0, 13), (21, 72, 20), 1.75)
        jaw(BLACK, (s * 74, 0, 44), (3, 53, 26), 1)
        for y in (-22, 22):
            jaw(STEEL, (s * 76, y, 44), (3.7, 3), 0.75, X)
            jaw(RUBBER, (s * 77.6, y, 44), (1.6, 0.4), 0.18, X)
        for y in range(-12, 13, 4):
            jaw(ALLOY, (s * 75.5, y, 44), (3, 1.6, 17), 0.55)
        for y in (-35, 35):
            jaw(ORANGE, (s * 70, y, 46), (5, 1.2, 22), 0.4)
        for y in (-25, 25):
            jaw(STEEL, (s * 69, y, 62.8), (3, 2), 0.55)
            jaw(BLACK, (s * 69, y, 63.8), (1.4, 0.35), 0.12)
    rig.add(
        sphere(0.025, 80),
        Material((235, 126, 27), 0.28, 0.18),
        pose(),
        instance=3,
        parent="payload.body",
    )
    return rig
