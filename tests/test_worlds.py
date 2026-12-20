"""Independent geometry, lighting, state, and automatic splitting."""

import numpy as np
import pytest
import robographics as rg
from robographics.demo import demo


@pytest.mark.parametrize("quality", ["training", "studio"])
def test_independent_worlds(quality):
    r = rg.Renderer(129, 85, shadow_size=256, quality=quality)
    demos = [demo(name) for name in ("door", "gripper", "door")]
    scenes = [rig.scene for rig, _ in demos]
    cameras = [rig.camera for rig, _ in demos]
    worlds = r.prepare_worlds(scenes)
    scenes[2].light = rg.Light(direction=(0.4, -0.3, 1), intensity=1.2)
    for i, (rig, motion) in enumerate(demos):
        motion.apply(rig, 9 * i)
    full = r.render_worlds(worlds, cameras)
    rgb = r.render_worlds(worlds, cameras, rgb_only=True)
    np.testing.assert_array_equal(rgb, full.rgb)
    for i, (s, c) in enumerate(zip(scenes, cameras, strict=True)):
        for batch, single in zip(full, r.render(s, c), strict=True):
            np.testing.assert_array_equal(batch[i], single)
    assert not np.array_equal(full.rgb[0], full.rgb[2])
    with pytest.raises(ValueError):
        r.render_worlds(worlds, cameras[:2])
    with pytest.raises(ValueError):
        r.render_worlds(worlds, cameras, transforms=np.eye(4))
    scenes[1].add(rg.box((1, 1, 1)), instance=1)
    with pytest.raises(ValueError, match="geometry"):
        r.render_worlds(worlds, cameras)


def test_automatic_split_and_override():
    r = rg.Renderer(33, 31, quality="training")
    mesh = rg.box((0.5, 0.4, 0.5))
    scenes = [rg.Scene() for _ in range(513)]
    for i, s in enumerate(scenes):
        s.add(mesh, instance=i + 1)
    worlds = r.prepare_worlds(scenes)
    poses = worlds.transforms()
    poses[:, 1, 3] = np.arange(len(scenes)) * 0.001
    cam = rg.Camera((0, -1, 0), (0, 0, 0))
    f = r.render_worlds(worlds, cam, transforms=poses)
    np.testing.assert_array_equal(f.instance[:, 15, 16], np.arange(1, 514))
    np.testing.assert_allclose(f.depth[:, 15, 16], 0.8 + poses[:, 1, 3], atol=1e-6)
    assert all(not a.flags.writeable for a in f)
    np.testing.assert_allclose(r.render_worlds(worlds, cam).depth[:, 15, 16], 0.8, atol=1e-6)
    cams = [rg.Camera((0, -1 - distance, 0), (0, 0, 0)) for distance in poses[:, 1, 3]]
    views = r.render_batch(scenes[0], r.prepare_cameras(cams))
    np.testing.assert_allclose(views.depth[:, 15, 16], f.depth[:, 15, 16], atol=1e-6)


def test_repeated_scene_and_sparse_edits():
    s = rg.Scene()
    s.add(rg.box((0.1, 0.1, 0.1)), instance=4)
    s.add(rg.sphere(0.05), transform=rg.pose((0.2, 0, 0)), instance=5)
    line = rg.Scene()
    for j in range(10):
        line.place(s, rg.pose((j, 0, 0)), id_offset=10 * j)
    assert line.mesh_count == 2 and line.part_count == 20
    w = rg.WorldBatch([line, s])
    poses = w.pose_buffer()
    indices = w.placement_indices(world=0, instances=[4, 5])
    np.testing.assert_array_equal(indices, [0, 10])
    np.testing.assert_array_equal(w.placement_indices(instances=4), [0, 20])
    camera = rg.Camera((0, -1, 0), (0, 0, 0))
    r = rg.Renderer(65, 65, culling=True)
    other = rg.Renderer(65, 65, quality="training")

    def capture(renderer):
        return renderer.render_worlds(w, camera, transforms=poses).instance[:, 32, 32]

    np.testing.assert_array_equal(capture(r), [4, 4])
    np.testing.assert_array_equal(capture(other), [4, 4])
    poses[indices] = [rg.pose((0.4, 0, 0)), rg.pose()]
    np.testing.assert_array_equal(capture(r), [5, 4])
    poses[-2] = rg.pose((0.6, 0, 0))
    np.testing.assert_array_equal(capture(other), [5, 0])
    np.testing.assert_array_equal(capture(r), [5, 0])
    np.testing.assert_array_equal(r.render_worlds(w, camera).instance[:, 32, 32], [4, 4])
    np.testing.assert_array_equal(capture(r), [5, 0])
    with pytest.raises(ValueError):
        poses[0] = np.full((4, 4), np.nan)
    with pytest.raises(ValueError):
        r.render_worlds(rg.WorldBatch([line]), camera, transforms=poses)
    with pytest.raises(ValueError):
        line.place(s, id_offset=-4)


def test_bad_world_inputs():
    for source in ([], [rg.Scene()], [None]):
        with pytest.raises(ValueError):
            rg.WorldBatch(source)
    with pytest.raises(ValueError):
        rg.Renderer(64, 48, quality="unknown")
