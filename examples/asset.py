"""Build an original miniature inspection camera, export GLB and render the imported file."""

from pathlib import Path

import numpy as np
import robographics as rg
import trimesh as tm
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "docs"
DARK = (32, 41, 49)
BODY = (39, 95, 109)
STEEL = (172, 181, 184)
AMBER = (235, 103, 36)


def plate():
    image = Image.new("RGB", (840, 360), (22, 33, 43))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 25, 360), fill=AMBER)
    draw.text((69, 30), "RG   /   08", fill="white", font=ImageFont.load_default(size=116))
    draw.text(
        (74, 186),
        "MACHINE VISION     /     8 mm",
        fill=(202, 225, 228),
        font=ImageFont.load_default(size=42),
    )
    for i in range(80):
        x = 76 + 9 * i
        draw.rectangle((x, 277, x + (i * i + 3 * i) % 7 + 1, 320), fill=(222, 235, 233))
    return image


def make_model(path):
    model = tm.Scene()
    # Design in millimetres, Z up. Export in metres, Y up.
    basis = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])

    def add(mesh, center, color, metal=0.45, rough=0.33, uv=None, image=None):
        mat = tm.visual.material.PBRMaterial(
            baseColorFactor=[*((np.array(color) / 255) ** 2.2), 1.0],
            baseColorTexture=image,
            metallicFactor=metal,
            roughnessFactor=rough,
        )
        mesh.visual = tm.visual.texture.TextureVisuals(uv=uv, material=mat)
        mesh.apply_scale(0.001)
        model.add_geometry(mesh, transform=rg.pose(basis @ np.array(center) * 0.001, basis))

    def block(xyz, dims, color):
        add(tm.creation.box(extents=dims), xyz, color)

    def ring(y, r, h, color, hole=0, metal=0.76, rough=0.3, x=0, z=40):
        geom = (
            tm.creation.annulus(hole, r, h, sections=80)
            if hole
            else tm.creation.cylinder(r, h, sections=80)
        )
        geom.apply_transform(tm.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        add(geom, (x, y, z), color, metal, rough)

    block((0, 0, 40), (64, 80, 64), BODY)
    for y in [-39, 39]:
        block((0, y, 40), (66, 5, 66), DARK)
        block((0, y * 0.92, 40), (64.5, 1.5, 64.5), AMBER)
    for x in range(-29, 30, 4):
        block((x, 0, 73), (2.2, 70, 3.4), BODY)
    for sign in [-1, 1]:
        for z in [11, 15, 19, 23, 57, 61, 65, 69]:
            block((sign * 32, 0, z), (3, 70, 2), BODY)
        for other in [-1, 1]:
            x, z = sign * 26, 40 + other * 26
            ring(-42, 3.3, 1.7, STEEL, x=x, z=z)
            ring(-43, 1.7, 0.4, DARK, x=x, z=z)
            block((x, -43.3, z), (2.7, 0.4, 0.7), STEEL)
    # Nameplate on the right face. Texture coordinates follow the part.
    corners = [[32.15, -30, 27], [32.15, 30, 27], [32.15, 30, 53], [32.15, -30, 53]]
    add(
        tm.Trimesh(corners, [[0, 1, 2], [0, 2, 3]], process=False),
        (0, 0, 0),
        (255, 255, 255),
        0.12,
        0.45,
        [[0, 0], [1, 0], [1, 1], [0, 1]],
        plate(),
    )
    ring(-44, 25, 5, STEEL)
    ring(-48, 23, 4, DARK)
    ring(-51, 21, 3, AMBER, metal=0.15)
    ring(-59, 22, 14, DARK)
    for y in range(-65, -53, 2):
        ring(y, 22.5, 0.8, (55, 61, 68))
    ring(-70, 21, 8, DARK)
    ring(-73, 21.4, 1.5, STEEL)
    ring(-78, 22, 9, DARK, 15)
    ring(-82, 20, 1.5, (67, 75, 82), 16)
    ring(-77, 15, 2, (17, 29, 54), metal=0.3, rough=0.1)
    ring(-79, 12, 2, (38, 74, 96), 7)
    lens = tm.creation.icosphere(subdivisions=4, radius=7.4)
    lens.apply_scale((1, 0.56, 1))
    lens.vertex_normals = lens.vertices / np.array([1, 0.56**2, 1])
    add(lens, (0, -77.2, 40), (22, 62, 77), 0.62, 0.11)
    block((0, 3, 5), (50, 66, 10), DARK)
    block((0, 3, 2), (62, 70, 4), STEEL)
    model.export(path)


def render(path):
    asset = rg.load_asset(path)
    scene = rg.Scene(rg.Light((-0.45, -0.68, 1), (0, -0.02, 0.03), 0.19, 3.1))
    asset.add_to(scene)
    scene.add(
        rg.box((4, 4, 0.02)),
        rg.Material((144, 153, 161), 0.8, 0, "stone"),
        rg.pose((0, 0, -0.01)),
        instance=1000,
    )
    camera = rg.Camera((0.23, -0.26, 0.14), (0, -0.02, 0.037), fovy=20)
    renderer = rg.Renderer(2400, 1440, shadow_size=2048)
    rgb = renderer.rgb(scene, camera)
    Image.fromarray(rgb).resize((1200, 720), Image.Resampling.LANCZOS).save(
        OUT / "sensor.jpg", quality=94
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    make_model(OUT / "sensor.glb")
    render(OUT / "sensor.glb")
