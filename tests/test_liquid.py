import numpy as np
import robographics as rg


def test_smooth_surface():
    xyz = np.indices((4, 5, 6)).reshape(3, -1).T * 0.01
    mesh = rg.LiquidSurface(xyz, 0.01)
    data = np.frombuffer(mesh._data, dtype="<f4").reshape(-1, 6)[: mesh.triangles * 3]
    p, n = data[:, :3], data[:, 3:]
    assert mesh.triangles and p.min() < 0 and np.all(p.max(0) > xyz.max(0))
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6)
    assert np.all(np.einsum("ij,ij->i", p - xyz.mean(0), n) > 0)
    mesh.update(xyz + 0.01)
    moved = np.frombuffer(mesh._data, dtype="<f4").reshape(-1, 6)[: mesh.triangles * 3]
    np.testing.assert_allclose(moved[:, :3].mean(0), xyz.mean(0) + 0.01, atol=0.002)


def test_moving_liquid_texture_and_rewind():
    p = np.indices((6, 7, 8)).reshape(3, -1).T * 0.01 - 0.03
    mesh = rg.LiquidSurface(p[:1], 0.01)
    scene = rg.Scene()
    scene.add(mesh, instance=2)
    wall = rg.Mesh(
        [[-1, 0.2, -1], [1, 0.2, -1], [0, 0.2, 1]],
        [[0, 1, 2]],
        uv=[[0, 0], [1, 0], [0.5, 1]],
        texture=np.full((2, 2, 3), 128, np.uint8),
    )
    scene.add(wall, instance=3)
    worlds = rg.WorldBatch([scene])
    camera = rg.Camera((0, -0.23, 0), (0, 0, 0))
    r = rg.Renderer(100, 80, quality="training")
    reset = r.render_worlds(worlds, camera)
    mesh.update(p)
    wet = r.render_worlds(worlds, camera)
    assert np.sum(wet.instance == 2) > 500
    assert (wet.depth < reset.depth).any()
    mesh.update(np.empty((0, 3)))
    assert (r.render_worlds(worlds, camera).instance == 3).all()
    mesh.update(p[:1])
    rewind = r.render_worlds(worlds, camera)
    for a, b in zip(reset, rewind, strict=True):
        np.testing.assert_array_equal(a, b)
