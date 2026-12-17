"""Projection conventions, PBR surfaces and reusable imported placements."""

import numpy as np
import pytest
import robographics as rg


def test_projection_models():
    cam = rg.Camera((0, -1, 0), (0, 0, 0), intrinsics=(220, 310, 96, 42))
    clip = cam.matrix(320, 200) @ [0.1, 0, 0.05, 1]
    pixels = (clip[:2] / clip[3] * [1, -1] + 1) * [160, 100] - 0.5
    np.testing.assert_allclose(pixels, [118, 26.5])
    ortho = rg.Camera((0, -1, 0), (0, 0, 0), ortho_height=0.5)
    for y in (0, 1):
        p = ortho.matrix(300, 200) @ [0.375, y, 0.25, 1]
        np.testing.assert_allclose(p[[0, 1, 3]], [1, 1, 1])
    for options in [
        {"intrinsics": (1, 0, 0, 0)},
        {"ortho_height": -1},
        {"intrinsics": (1, 1, 0, 0), "ortho_height": 1},
    ]:
        with pytest.raises(ValueError):
            rg.Camera((0, -1, 0), (0, 0, 0), **options).matrix(100, 100)


UV = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
POINTS = np.column_stack((UV[:, 0] - 0.5, np.zeros(4), 0.5 - UV[:, 1]))
FACES = [[0, 1, 2], [0, 2, 3]]
IMAGE = np.array(
    [[[255, 20, 20, 255], [0, 255, 0, 255]], [[0, 0, 255, 255], [255, 0, 0, 0]]], np.uint8
)
CAM = rg.Camera((0, -1, 0), (0, 0, 0), ortho_height=1)


def check_panel(frame):
    np.testing.assert_array_equal(frame.instance[32::64, 32::64], [[1, 1], [1, 0]])
    np.testing.assert_array_equal(frame.rgb[32::64, 32::64].argmax(axis=-1), [[0, 1], [2, 0]])
    assert frame.depth[96, 96] == 0


def test_texture_mask_and_switching():
    r = rg.Renderer(128, 128)
    s = rg.Scene()
    mesh = rg.Mesh(POINTS, FACES, uv=UV, texture=IMAGE)
    s.add(mesh, instance=1)
    check_panel(r.render(s, CAM))
    plain = rg.Scene()
    plain.add(rg.box((2, 0.1, 2)), instance=2)
    assert (r.render(plain, CAM).instance == 2).all()
    check_panel(r.render(s, CAM))
    s.add(rg.box((2, 0.1, 2)), transform=rg.pose((0, 0.4, 0)), instance=2)
    frame = r.render(s, CAM)
    assert frame.instance[96, 96] == 2 and frame.depth[96, 96] > 1
    with pytest.raises(ValueError):
        rg.Mesh(POINTS, FACES, uv=np.zeros((3, 2)), texture=IMAGE)


@pytest.mark.parametrize("ext", ("glb", "gltf", "obj", "stl"))
def test_asset_roundtrip(tmp_path, ext):
    tm = pytest.importorskip("trimesh", minversion="5.0")
    path = tmp_path / ("part." + ext)
    tm.creation.box(extents=(1, 2, 3)).export(path)
    asset = rg.load_asset(path, scale=0.1)
    size = [0.1, 0.3, 0.2] if ext.startswith("gl") else [0.1, 0.2, 0.3]
    np.testing.assert_allclose(np.ptp(asset.bounds, axis=0), size)
    scene = rg.Scene()
    obj = asset.add_to(scene)
    asset.add_to(scene, first_instance=2)
    assert scene.mesh_count == 1 and scene.part_count == 2
    obj.set_pose(rg.pose((1, 0, 0)))
    poses = rg.WorldBatch([scene]).transforms()
    np.testing.assert_array_equal(poses[:, 0, 3], [1, 0])


def test_glb_textures_and_scale(tmp_path):
    tm = pytest.importorskip("trimesh", minversion="5.0")
    image = pytest.importorskip("PIL.Image")
    mat = tm.visual.material.PBRMaterial(
        baseColorTexture=image.fromarray(IMAGE),
        metallicRoughnessTexture=image.fromarray(np.full((2, 2, 3), 128, np.uint8)),
        metallicFactor=0.05,
        roughnessFactor=0.9,
        alphaMode="MASK",
    )
    uv = UV.copy()
    uv[:, 1] = 1 - uv[:, 1]
    visual = tm.visual.texture.TextureVisuals(uv=uv, material=mat)
    tri = tm.Trimesh(POINTS, FACES, visual=visual, process=False)
    model = tm.Scene()
    model.add_geometry(tri, transform=np.diag([2.0, 2.0, 2.0, 1.0]))
    path = tmp_path / "panel.glb"
    model.export(path)
    asset = rg.load_asset(path, up="Z", scale=0.5)
    s = rg.Scene()
    asset.add_to(s)
    check_panel(rg.Renderer(128, 128).render(s, CAM))
    assert asset.parts[0].material.roughness == pytest.approx(0.9)
