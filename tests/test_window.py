"""Exercise window input and presentation without requiring a desktop session."""

import pytest
from robographics.demo import demo
from robographics.viewer import view


def test_viewer_controls(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pg = pytest.importorskip("pygame")

    def key(k):
        return pg.event.Event(pg.KEYDOWN, key=k)

    events = iter(
        [
            [key(pg.K_SPACE)],
            [key(pg.K_RIGHT), key(pg.K_TAB)],
            [key(pg.K_TAB)],
            [key(pg.K_TAB), pg.event.Event(pg.MOUSEWHEEL, y=1)],
            [key(pg.K_r), pg.event.Event(pg.MOUSEMOTION, rel=(10, 8), buttons=(1, 0, 0))],
            [key(pg.K_ESCAPE)],
        ]
    )
    captions = []
    monkeypatch.setattr(pg.event, "get", lambda: next(events))
    monkeypatch.setattr(pg.display, "set_caption", captions.append)
    view(*demo(), width=160, height=120)
    assert len(captions) == 5
    for channel, caption in zip(("RGB", "Depth", "Instance", "Normal"), captions):
        assert channel in caption
    assert not pg.display.get_init()
