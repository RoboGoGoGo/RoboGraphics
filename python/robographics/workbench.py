"""Assembly bench with static dressing around the moving parallel gripper."""

from .core import Camera, Light, Material
from .models import (
    ALLOY,
    BLACK,
    BRASS,
    INK,
    IVORY,
    ORANGE,
    RAIL,
    RUBBER,
    STEEL,
    Y,
    _Builder,
    gripper,
)

SLATE = Material((54, 68, 78), 0.66, 0.12, "stone")
GLACIER = Material((140, 181, 186), 0.41, 0.16)
TURQUOISE = Material((35, 134, 139), 0.37, 0.15)
PAPER = Material((245, 242, 231), 0.88)


def _drawers(b):
    # Shallow parts drawers, each with its own segmentation label and stock code.
    housing = b.part(6)
    housing(INK, (-95, 243, 92), (496, 142, 224), 5)
    housing(BLACK, (-95, 172, 92), (480, 3, 209), 1)
    housing(STEEL, (-95, 241, 205), (500, 146, 4), 1)
    for row in range(5):
        for col in range(8):
            number = 8 * row + col
            front = b.part(10 + number)
            color = (TURQUOISE, GLACIER, IVORY, GLACIER, TURQUOISE)[(col // 3 + row) % 5]
            x, z = -301.5 + col * 59, 10 + 41 * row
            front(color, (x, 166, z), (56, 13, 38), 2)
            front(INK, (x, 159, z - 6), (42, 3, 10), 1)
            front(ALLOY, (x, 155, z - 3), (44, 10, 3), 1)
            front(STEEL, (x, 151, z - 5), (44, 3, 6), 1)
            front(PAPER, (x, 159, z + 9), (37, 1.5, 11), 0.4)
            front(ORANGE if col % 3 == 0 else INK, (x - 14, 158, z + 9), (6, 1, 10))
            for bit in range(6):
                w = 2.6 if number & (1 << bit) else 1.2
                front(BLACK, (x - 7 + 4 * bit, 158, z + 9), (w, 1, 7))


def _supply(b):
    # Benchtop DC supply with a pair of recessed meters, terminals and side vents.
    case = b.part(7)
    for x in (203, 316):
        for y in (153, 266):
            case(RUBBER, (x, y, -14), (10, 12), 1)
    case(IVORY, (260, 210, 62), (170, 170, 140), 7)
    case(ALLOY, (260, 125, 62), (160, 6, 130), 2)
    case(BLACK, (237, 121, 86), (95, 6, 65), 2)
    for z, color in ((99, ORANGE), (72, GLACIER)):
        # Seven-segment readouts, 24.0 V and 0.50 A.
        for i, bars in enumerate(
            ("abdeg", "bcfg", "abcdef") if z == 99 else ("abcdef", "acdfg", "abcdef")
        ):
            x = 212 + i * 24
            for j, label in enumerate("agd"):
                if label in bars:
                    case(color, (x, 117.5, z + 9 - j * 9), (11, 1.5, 2))
            for j, label in enumerate("fbec"):
                if label in bars:
                    case(
                        color,
                        (x + (j % 2 * 2 - 1) * 6, 117.5, z + (4.5 if j < 2 else -4.5)),
                        (2, 1.5, 7),
                    )
        case(color, (246 if z == 99 else 222, 117.5, z - 9), (2.5, 1.5, 2.5))
        case(INK, (309, 121, z), (13, 5), 0.8, Y)
        case(STEEL, (309, 111, z), (10, 16), 1.4, Y)
        case(BLACK, (309, 103, z + 6), (1.5, 1, 7))
    for i, color in enumerate((BLACK, TURQUOISE, ORANGE)):
        x = 251 + i * 29
        case(color, (x, 115, 24), (10, 15), 1.4, Y)
        case(BRASS, (x, 107, 24), (6, 3), 0.5, Y)
        case(RUBBER, (x, 105, 24), (3.5, 2), 0.5, Y)
    case(BLACK, (210, 120, 24), (22, 9, 28), 2)
    case(ORANGE, (210, 115, 24), (16, 6, 21), 2)
    for i in range(12):
        case(BLACK, (345, 171 + i * 8, 82), (1, 3, 54))
        case(BLACK, (260, 171 + i * 8, 132), (99, 3, 1))


def _trays(b):
    for i, x in enumerate((-216, 216)):
        tray = b.part(8 + i)
        tray(INK, (x, 0, -17), (136, 164, 6), 2)
        tray(SLATE, (x, 0, -13), (130, 158, 4), 1)
        for s in (-1, 1):
            tray(INK, (x + s * 66, 0, -9), (4, 164, 19), 1)
            tray(INK, (x, s * 80, -9), (130, 4, 19), 1)
        for r in range(5):
            for c in range(4):
                px, py = x + 30 * c - 45, r * 30 - 60
                tray(RUBBER, (px, py, -11), (13, 2), 0.4)
                if (r + 2 * c + i) % 5 == 0:
                    continue
                part = b.part(50 + i * 20 + 4 * r + c)
                finish = BRASS if (c + i) % 3 == 0 else STEEL
                part(finish, (px, py, -7), (11, 6), 0.7)
                part(finish, (px, py, 3), (7, 15), 1)
                part(RUBBER, (px, py, 6), (7.4, 2), 0.4)
                part(BLACK, (px, py, 10.5), (4, 0.3))


def workbench():
    """Replay the gripper in a furnished inspection station. Added geometry is visual only."""
    rig = gripper(ground=False)
    rig.camera = Camera((0.385, -0.72, 0.39), (0.024, 0.045, 0.052), fovy=29)
    rig.scene.light = Light((-0.55, -0.65, 1), (0, 0.06, 0.04), 0.55, 3.2)
    b = _Builder(rig)
    desk = b.part(5)
    desk(RAIL, (0, 45, -39), (1450, 660, 38), 3)
    for x in (-656, 656):
        for y in (-227, 317):
            desk(INK, (x, y, -437), (64, 64, 758), 3)
            desk(RUBBER, (x, y, -823), (66, 66, 14), 2)
        desk(ALLOY, (x, 45, -104), (58, 540, 84), 2)
    desk(INK, (0, 317, -210), (1300, 52, 280), 2)
    desk(SLATE, (0, 0, -840), (25000, 25000, 20))
    desk(Material((172, 187, 186), 0.85, 0, "stone"), (0, 391, 200), (5000, 28, 2600))
    desk(SLATE, (0, 10, -21), (268, 224, 6), 2)
    for i in range(-12, 13):
        desk(GLACIER, (i * 10, 10, -18), (0.35, 200, 0.1))
    for i in range(-9, 12):
        desk(GLACIER, (0, i * 10, -18), (240, 0.35, 0.1))
    _drawers(b)
    _supply(b)
    _trays(b)
    return rig
