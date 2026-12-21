"""Executed only by Blender in a fresh background process."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def material(folder, mesh, packed, opt):
    mat = bpy.data.materials.new("Optical surface")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    wire = mat.node_tree.links.new
    shader = nodes.get("Principled BSDF")
    inp = shader.inputs
    albedo = opt["color"] or packed[:3]
    rough = packed[4] if opt["roughness"] is None else opt["roughness"]
    metal = 0.0 if opt["transmission"] else packed[5]
    inp["Base Color"].default_value = (*albedo, 1)
    inp["Roughness"].default_value = rough
    inp["Metallic"].default_value = metal
    inp["IOR"].default_value = opt["ior"]
    inp["Transmission Weight"].default_value = opt["transmission"]
    alpha = 1.0 - (packed[6] % 1) * 2
    inp["Alpha"].default_value = alpha

    def texture(path, data):
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(path), check_existing=True)
        if data:
            tex.image.colorspace_settings.name = "Non-Color"
        tex.image.alpha_mode = "CHANNEL_PACKED"
        return tex.outputs

    def scalar(source, factor, dest):
        mult = nodes.new("ShaderNodeMath")
        mult.operation = "MULTIPLY"
        mult.inputs[1].default_value = factor
        wire(source, mult.inputs[0])
        wire(mult.outputs[0], dest)

    if mesh:
        rgb = texture(folder / (mesh + "-0.png"), False)
        mix = nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 1.0
        mix.inputs[1].default_value = (*albedo, 1.0)
        wire(rgb["Color"], mix.inputs[2])
        wire(mix.outputs[0], inp["Base Color"])
        mask = rgb["Alpha"]
        if packed[6] < 8:
            step = nodes.new("ShaderNodeMath")
            step.operation = "GREATER_THAN"
            step.inputs[1].default_value = 0.5
            wire(mask, step.inputs[0])
            mask = step.outputs[0]
        scalar(mask, alpha, inp["Alpha"])
        split = nodes.new("ShaderNodeSeparateColor")
        wire(texture(folder / (mesh + "-1.png"), True)["Color"], split.inputs[0])
        scalar(split.outputs[1], rough, inp["Roughness"])
        scalar(split.outputs[2], metal, inp["Metallic"])
    finish = int(packed[6]) % 8
    normal = None
    if opt["normal_map"]:
        nm = nodes.new("ShaderNodeNormalMap")
        wire(texture(opt["normal_map"], True)["Color"], nm.inputs["Color"])
        normal = nm.outputs["Normal"]
    if opt["wear"]:
        coord = nodes.new("ShaderNodeTexCoord")
        mapping = nodes.new("ShaderNodeMapping")
        stretch = {1: (8, 1, 22), 2: (1, 9, 22), 3: (1, 28, 1), 5: (3, 3, 3)}.get(finish, (1, 1, 1))
        mapping.inputs["Scale"].default_value = stretch
        wire(coord.outputs["Object"], mapping.inputs["Vector"])
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = packed[7] * (65 if finish in (1, 2) else 550)
        noise.inputs["Detail"].default_value = 4.0
        wire(mapping.outputs["Vector"], noise.inputs["Vector"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = opt["wear"]
        bump.inputs["Distance"].default_value = 0.0004
        wire(noise.outputs["Fac"], bump.inputs["Height"])
        if normal is not None:
            wire(normal, bump.inputs["Normal"])
        normal = bump.outputs["Normal"]
        if not mesh:
            ramp = nodes.new("ShaderNodeValToRGB")
            for stop, k in zip(ramp.color_ramp.elements, (-1, 1), strict=True):
                stop.color = (*(max(0, c * (1 + k * opt["wear"] * 3)) for c in albedo), 1.0)
            wire(noise.outputs["Fac"], ramp.inputs[0])
            wire(ramp.outputs[0], inp["Base Color"])
    if normal is not None:
        wire(normal, inp["Normal"])
    return mat


def geometry(folder, parts, collection):
    cache = {}
    for group in parts:
        name = group["name"]
        rows = np.load(folder / (name + ".npy"), allow_pickle=False).reshape(-1, 6)
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(rows[:, :3].tolist(), [], np.arange(len(rows)).reshape(-1, 3).tolist())
        mesh.polygons.foreach_set("use_smooth", np.ones(len(rows) // 3, dtype=np.bool_))
        mesh.normals_split_custom_set(rows[:, 3:].tolist())
        if group["textured"]:
            uv = np.load(folder / (name + "-uv.npy"), allow_pickle=False)
            mesh.uv_layers.new().data.foreach_set("uv", uv.ravel())
        mesh.update()
        mesh.materials.append(None)
        for transform, paint, opt in group["instances"]:
            tex = name if group["textured"] else None
            key = (tex, tuple(paint[:3] + paint[4:]), str(opt))
            if key not in cache:
                cache[key] = material(folder, tex, paint, opt)
            obj = bpy.data.objects.new("part", mesh)
            collection.objects.link(obj)
            obj.material_slots[0].link = "OBJECT"
            obj.material_slots[0].material = cache[key]
            obj.matrix_world = Matrix(transform)


def lighting(scene, config):
    light = config["light"]
    sun = bpy.data.lights.new("Key", "SUN")
    sun.energy = light["intensity"]
    sun.color = light["color"]
    sun.angle = 0.012 * light["softness"]
    obj = bpy.data.objects.new("Key", sun)
    scene.collection.objects.link(obj)
    obj.rotation_euler = Vector(light["direction"]).to_track_quat("Z", "Y").to_euler()
    # Match the raster fill with a broad source opposite the key, scaled to
    # the shadow volume so a small rig and a large cell get equal irradiance.
    if max(light["fill"]) > 0:
        radius = light["radius"]
        x, y, z = Vector(light["direction"]).normalized()
        target = Vector(light["target"])
        for direction, power, width in [
            ((-x, -y, 0.75), 42, 0.65),
            ((x, y, z), 68, 1.35),
        ]:
            lamp = bpy.data.lights.new("Softbox", "AREA")
            lamp.shape = "RECTANGLE"
            lamp.size = width * radius
            lamp.size_y = 1.4 * radius
            lamp.energy = power * radius**2 * max(light["fill"]) / 0.29
            lamp.color = [v / max(light["fill"]) for v in light["fill"]]
            box = bpy.data.objects.new("Softbox", lamp)
            scene.collection.objects.link(box)
            box.location = target + Vector(direction).normalized() * (1.8 * radius)
            box.rotation_euler = (target - box.location).to_track_quat("-Z", "Y").to_euler()
    world = bpy.data.worlds.new("HDR")
    scene.world = world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    wire = world.node_tree.links.new
    env = nodes.new("ShaderNodeTexEnvironment")
    defaults = Path(bpy.utils.system_resource("DATAFILES", path="studiolights/world"))
    env.image = bpy.data.images.load(str(config["environment"] or defaults / "studio.exr"))
    rotation = nodes.new("ShaderNodeMapping")
    rotation.inputs["Rotation"].default_value[2] = light["rotation"]
    wire(nodes.new("ShaderNodeTexCoord").outputs["Generated"], rotation.inputs["Vector"])
    wire(rotation.outputs["Vector"], env.inputs["Vector"])
    bg = nodes.get("Background")
    bg.inputs["Strength"].default_value = config["strength"]
    wire(env.outputs["Color"], bg.inputs["Color"])


def render(folder):
    config = json.loads((folder / "setup.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = config["samples"]
    scene.cycles.use_denoising = config["denoise"]
    scene.cycles.max_bounces = config["bounces"]
    scene.cycles.transmission_bounces = config["bounces"]
    scene.cycles.seed = config["seed"]
    scene.render.use_persistent_data = True
    if config["device"] != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = config["device"]
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = dev.type == config["device"]
        if not any(dev.use for dev in prefs.devices):
            raise RuntimeError("Requested Cycles device unavailable")
        scene.cycles.device = "GPU"
    geometry(folder, config["parts"], scene.collection)
    lighting(scene, config)
    lens = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.resolution_percentage = 100
    for i, cal in enumerate(config["cameras"]):
        w, h = cal["width"], cal["height"]
        k = cal["K"]
        ratio = k[0][0] / k[1][1]
        if not 0.01 <= ratio <= 100:
            raise ValueError("Unsupported pixel aspect")
        scene.render.pixel_aspect_x = max(1.0, 1.0 / ratio)
        scene.render.pixel_aspect_y = max(1.0, ratio)
        scene.render.resolution_x = w
        scene.render.resolution_y = h
        lens.sensor_fit = "HORIZONTAL"
        lens.sensor_width = 36
        lens.lens = k[0][0] * 36 / w
        lens.shift_x = ((w - 1) / 2 - k[0][2]) / w
        lens.shift_y = (k[1][2] - (h - 1) / 2) * ratio / w
        lens.clip_start = cal["near_clip_m"]
        lens.clip_end = cal["far_clip_m"]
        camera.matrix_world = Matrix(cal["camera_to_world_cv"]) @ Matrix.Diagonal((1, -1, -1, 1))
        scene.view_settings.exposure = float(np.log2(cal["exposure"]))
        scene.render.filepath = str(folder / f"{i}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    render(Path(sys.argv[-1]))
