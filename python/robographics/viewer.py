"""Optional SDL presentation. The native renderer supplies every 3D frame."""

import math
from dataclasses import replace
from time import perf_counter

import numpy as np

from .core import Renderer


def orbit(camera, yaw, pitch, zoom):
    offset = np.subtract(camera.eye, camera.target)
    radius = np.linalg.norm(offset)
    azimuth = math.atan2(offset[1], offset[0]) + yaw
    elevation = np.clip(math.asin(offset[2] / radius) + pitch, -1.5, 1.5)
    c = math.cos(elevation)
    delta = (
        radius
        * zoom
        * np.array([c * math.cos(azimuth), c * math.sin(azimuth), math.sin(elevation)])
    )
    return replace(camera, eye=tuple(camera.target + delta))


def view(rig, motion, *, width=960, height=600):
    import pygame as pg

    renderer = Renderer(width, height)
    pg.display.init()
    try:
        window = pg.display.set_mode((width, height))
        clock = pg.time.Clock()
        playing = True
        yaw = pitch = position = 0.0
        zoom = 1.0
        count = len(motion.frames)
        channel = 0
        labels = ["RGB", "Depth", "Instance", "Normal"]
        previous = None
        last = perf_counter()
        while True:
            now = perf_counter()
            if playing:
                position = (position + (now - last) * motion.hz) % count
            last = now
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    return
                if event.type == pg.KEYDOWN:
                    if event.key == pg.K_ESCAPE:
                        return
                    if event.key == pg.K_SPACE:
                        playing = not playing
                    if event.key == pg.K_TAB:
                        channel = (channel + 1) % 4
                    if event.key == pg.K_r:
                        yaw = pitch = position = 0.0
                        zoom = 1.0
                    if event.key in (pg.K_LEFT, pg.K_RIGHT):
                        playing = False
                        position = (int(position) + (1 if event.key == pg.K_RIGHT else -1)) % count
                if event.type == pg.MOUSEMOTION and event.buttons[0]:
                    yaw -= event.rel[0] * 0.008
                    pitch = max(-2, min(2, pitch + event.rel[1] * 0.008))
                if event.type == pg.MOUSEWHEEL:
                    zoom = np.clip(zoom * math.exp(-event.y * 0.09), 0.35, 3)
            index = int(position)
            current = (index, yaw, pitch, zoom, channel)
            if previous != current:
                previous = current
                motion.apply(rig, index)
                camera = orbit(rig.camera, yaw, pitch, zoom)
                pixels = preview(renderer, rig.scene, camera, channel)
                pg.display.set_caption(
                    f"RoboGraphics   •   {labels[channel]}   •   {index}/{count - 1}   |   Space pause   ← → step   Tab channel   R reset"
                )
                window.blit(pg.image.frombuffer(pixels.tobytes(), (width, height), "RGB"), (0, 0))
                pg.display.flip()
            clock.tick(90)
    finally:
        pg.display.quit()


def preview(renderer, scene, camera, channel):
    if channel == 0:
        return renderer.rgb(scene, camera)
    frame = renderer.render(scene, camera)
    if channel == 1:
        distance = np.linalg.norm(np.subtract(camera.eye, camera.target))
        gray = (np.clip(1.5 - frame.depth / distance, 0, 1) * 255).astype(np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, 2)
    elif channel == 2:
        rgb = (frame.instance[:, :, None] * np.array([71, 141, 225], np.uint32) % 251).astype(
            np.uint8
        )
    else:
        rgb = np.clip((frame.normal + 1) * 127.5, 0, 255).astype(np.uint8)
    rgb[frame.instance == 0] = 0
    return rgb
