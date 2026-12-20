import numpy as np
import pytest
import robographics as rg


@pytest.mark.parametrize("tensor", [False, True])
def test_heterogeneous_stream(tensor):
    if tensor:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("Needs CUDA")
    renderer = rg.Renderer(80, 64, device="cuda" if tensor else "auto", quality="training")
    scenes = []
    cam = rg.Camera((0, -1, 0), (0, 0, 0))
    for i in range(9):
        scene = rg.Scene()
        scene.add(rg.box((0.2, 0.1, 0.15)), instance=i + 1)
        if i % 2:
            scene.add(rg.sphere(0.06), transform=rg.pose((0.14, 0, 0.1)), instance=i + 11)
        scenes.append(scene)
    worlds = rg.WorldBatch(scenes)
    p = worlds.transforms()
    p[:, 0, 3] += 0.02
    ref = renderer.render_worlds(worlds, cam, transforms=p)
    it = renderer.iter_worlds(
        worlds,
        cam,
        chunk_size=4,
        tensor=tensor,
        transforms=torch.tensor(p, device="cuda") if tensor else p,
    )
    chunks = list(it)
    assert [i for i, _ in chunks] == [0, 4, 8]
    for i, b in chunks:
        for a, c in zip(b, ref, strict=True):
            np.testing.assert_array_equal(a.cpu().numpy() if tensor else a, c[i : i + len(a)])
    other = renderer.iter_worlds(worlds, cam, chunk_size=3, rgb_only=True)
    next(other)
    renderer.render(scenes[0], cam)
    with pytest.raises(RuntimeError, match="interrupted"):
        next(other)
