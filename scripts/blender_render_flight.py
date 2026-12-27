#!/usr/bin/env python
"""Render a 3D point-flight trajectory as an animated insect swarm in Blender.

Run from Blender's bundled Python environment, for example:

    blender --background --python scripts/blender_render_flight.py -- \
        --trajectory results/flight/flying_3d/seed0/trajectory.csv \
        --output-dir results/cg-video --agents 40 --start-step 0 --end-step 59

The trajectory remains the scientific input.  Body orientation comes from
velocity; wing flapping and size variation are deterministic presentation
choices (see ``swarm_sim.cg_animation``), not simulated aerodynamics.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swarm_sim.cg_animation import individual_scale, wing_flap_angle  # noqa: E402

SCALE = 0.12
CENTER = Vector((25.0, 25.0, 12.0))


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--agents", type=int, default=40)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--end-step", type=int, default=59)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--flap-hz", type=float, default=8.0)
    parser.add_argument("--camera-scale", type=float, default=1.0, help="multiply the default camera distance (smaller = closer)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stills", type=str, default=None, help="comma-separated steps to render as stills instead of an animation")
    parser.add_argument("--format", choices=("pngs", "mp4"), default="pngs")
    return parser.parse_args(argv)


def load_trajectory(path: Path) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"step", "time", "agent_id", "x", "y", "z", "v_x", "v_y", "v_z"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"trajectory must contain columns: {sorted(required)}")
        for row in reader:
            grouped[int(row["step"])].append(
                {
                    "time": float(row["time"]),
                    "id": int(row["agent_id"]),
                    "pos": Vector((float(row["x"]), float(row["y"]), float(row["z"]))),
                    "vel": Vector((float(row["v_x"]), float(row["v_y"]), float(row["v_z"]))),
                }
            )
    return dict(grouped)


def ellipsoid_mesh(name: str, radii: tuple[float, float, float], segments: int = 14, rings: int = 9) -> bpy.types.Mesh:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    rx, ry, rz = radii
    for ring_index in range(rings + 1):
        phi = math.pi * ring_index / rings
        for segment_index in range(segments):
            theta = 2.0 * math.pi * segment_index / segments
            vertices.append(
                (
                    rx * math.cos(phi),
                    ry * math.sin(phi) * math.cos(theta),
                    rz * math.sin(phi) * math.sin(theta),
                )
            )
    for ring_index in range(rings):
        for segment_index in range(segments):
            a = ring_index * segments + segment_index
            b = ring_index * segments + (segment_index + 1) % segments
            c = (ring_index + 1) * segments + (segment_index + 1) % segments
            d = (ring_index + 1) * segments + segment_index
            faces.append((a, b, c, d))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    return mesh


def tapered_mesh(name: str, length: float, max_radius: float) -> bpy.types.Mesh:
    """Lathe a tapered abdomen/profile along +X (point toward -X)."""
    segments = 12
    profile = [(0.0, 0.02), (0.25, 0.55), (0.55, 1.0), (0.85, 0.72), (1.0, 0.18)]
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for fraction, radius_scale in profile:
        x = -length * fraction
        radius = max_radius * radius_scale
        for segment_index in range(segments):
            theta = 2.0 * math.pi * segment_index / segments
            vertices.append((x, radius * math.cos(theta), radius * math.sin(theta)))
    for profile_index in range(len(profile) - 1):
        for segment_index in range(segments):
            a = profile_index * segments + segment_index
            b = profile_index * segments + (segment_index + 1) % segments
            c = (profile_index + 1) * segments + (segment_index + 1) % segments
            d = (profile_index + 1) * segments + segment_index
            faces.append((a, b, c, d))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    return mesh


def wing_mesh(name: str, side: int) -> bpy.types.Mesh:
    sign = 1.0 if side > 0 else -1.0
    vertices = [
        (0.14, 0.0, 0.0),
        (-0.02, sign * 0.28, 0.01),
        (-0.30, sign * 0.70, 0.02),
        (-0.08, sign * 0.88, 0.02),
        (0.08, sign * 0.62, 0.01),
    ]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], [(0, 1, 2, 3, 4)])
    mesh.update()
    return mesh


def wing_vein_mesh(name: str, side: int) -> bpy.types.Mesh:
    """Thin raised strips on the wing membrane: one main vein and two branches."""
    sign = 1.0 if side > 0 else -1.0
    root = Vector((0.10, 0.0))
    targets = [
        Vector((-0.08, sign * 0.84)),
        Vector((-0.28, sign * 0.68)),
        Vector((0.06, sign * 0.58)),
    ]
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for vein_index, target in enumerate(targets):
        direction = target - root
        direction.normalize()
        perpendicular = Vector((-direction.y, direction.x))
        half_width = 0.022 if vein_index == 0 else 0.014
        base = len(vertices)
        for point, width_scale in ((root, 1.0), (target, 0.55)):
            vertices.append((point.x - perpendicular.x * half_width * width_scale, point.y - perpendicular.y * half_width * width_scale, 0.03))
            vertices.append((point.x + perpendicular.x * half_width * width_scale, point.y + perpendicular.y * half_width * width_scale, 0.03))
        faces.append((base, base + 1, base + 3, base + 2))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    return mesh


def make_material(name: str, color: tuple[float, ...], roughness: float = 0.55, alpha: float = 1.0) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    principled = material.node_tree.nodes["Principled BSDF"]
    principled.inputs["Base Color"].default_value = (*color, 1.0)
    principled.inputs["Roughness"].default_value = roughness
    principled.inputs["Alpha"].default_value = alpha
    if alpha < 1.0:
        for method in ("BLENDED", "DITHERED"):
            try:
                material.surface_render_method = method
                break
            except Exception:
                continue
    return material


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights):
        for item in list(collection):
            if item.users == 0:
                collection.remove(item)


def build_insect(
    agent_id: int,
    meshes: dict[str, bpy.types.Mesh],
    materials: dict[str, bpy.types.Material],
    collection: bpy.context.collection,
) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    parent = bpy.data.objects.new(f"agent_{agent_id}", None)
    collection.objects.link(parent)
    parent.empty_display_size = 0.1
    parent.rotation_mode = "QUATERNION"
    parent.scale = (individual_scale(agent_id),) * 3

    parts = [
        ("thorax", meshes["thorax"], materials["body"], (-0.02, 0.0, 0.0)),
        ("abdomen", meshes["abdomen"], materials["abdomen"], (-0.14, 0.0, 0.0)),
        ("head", meshes["head"], materials["body"], (0.23, 0.0, 0.01)),
        ("eye_L", meshes["eye"], materials["eye"], (0.29, 0.055, 0.035)),
        ("eye_R", meshes["eye"], materials["eye"], (0.29, -0.055, 0.035)),
    ]
    for suffix, mesh, material, location in parts:
        obj = bpy.data.objects.new(f"agent_{agent_id}_{suffix}", mesh)
        collection.objects.link(obj)
        obj.parent = parent
        obj.location = location
        if material not in list(mesh.materials):
            mesh.materials.append(material)

    # Six legs (three per side), angled down and outward with fore/aft spread.
    leg_specs = ((0.06, 0.55), (-0.06, 0.0), (-0.16, -0.55))
    for leg_index, (hip_x, spread) in enumerate(leg_specs):
        for side_name, side in (("L", 1), ("R", -1)):
            direction = Vector((spread, side * 0.85, -0.8)).normalized()
            leg = bpy.data.objects.new(
                f"agent_{agent_id}_leg_{side_name}{leg_index}", meshes["leg"]
            )
            collection.objects.link(leg)
            leg.parent = parent
            leg.location = Vector((hip_x, side * 0.09, -0.04)) + direction * 0.09
            leg.rotation_mode = "QUATERNION"
            leg.rotation_quaternion = direction.to_track_quat("X", "Z")

    # Short antennae angled forward and outward from the head.
    for side_name, side in (("L", 1), ("R", -1)):
        direction = Vector((0.85, side * 0.45, 0.35)).normalized()
        antenna = bpy.data.objects.new(
            f"agent_{agent_id}_antenna_{side_name}", meshes["leg"]
        )
        collection.objects.link(antenna)
        antenna.parent = parent
        antenna.location = Vector((0.28, side * 0.04, 0.06)) + direction * 0.05
        antenna.rotation_mode = "QUATERNION"
        antenna.rotation_quaternion = direction.to_track_quat("X", "Z")
        antenna.scale = (0.55, 0.8, 0.8)

    wings: dict[str, bpy.types.Object] = {}
    for side_name, side in (("L", 1), ("R", -1)):
        wing = bpy.data.objects.new(f"agent_{agent_id}_wing_{side_name}", meshes[f"wing_{side_name}"])
        collection.objects.link(wing)
        wing.parent = parent
        wing.location = (0.05, side * 0.06, 0.10)
        wings[side_name] = wing
        # Veins ride on the wing object, so they follow the flap animation.
        vein = bpy.data.objects.new(
            f"agent_{agent_id}_vein_{side_name}", meshes[f"vein_{side_name}"]
        )
        collection.objects.link(vein)
        vein.parent = wing
        vein.location = (0.0, 0.0, 0.004)
    return parent, wings["L"], wings["R"]


def setup_scene(width: int, height: int, camera_scale: float = 1.0) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.015, 0.025, 0.04, 1.0)
    background.inputs["Strength"].default_value = 0.6

    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("Sun", sun_data)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(50), 0, math.radians(35))

    fill_data = bpy.data.lights.new("Fill", type="AREA")
    fill_data.energy = 180.0
    fill_data.shape = "RECTANGLE"
    fill_data.size = 5.0
    fill = bpy.data.objects.new("Fill", fill_data)
    bpy.context.collection.objects.link(fill)
    fill.location = (0, -4, 5)

    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.55))
    ground = bpy.context.object
    ground.name = "Ground"
    ground_material = make_material("Ground", (0.035, 0.05, 0.065), roughness=0.95)
    ground.data.materials.append(ground_material)

    camera_data = bpy.data.cameras.new("Camera")
    camera_data.lens = 42
    camera = bpy.data.objects.new("Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    camera.location = Vector((8.5, -12.5, 6.5)) * camera_scale
    camera.rotation_mode = "QUATERNION"
    direction = Vector((0, 0, 0)) - camera.location
    camera.rotation_quaternion = direction.to_track_quat("-Z", "Y")
    scene.camera = camera
    # Aim the fill light at the swarm centre too.
    fill.rotation_mode = "QUATERNION"
    fill.rotation_quaternion = (Vector((0, 0, 0)) - fill.location).to_track_quat("-Z", "Y")


def main() -> None:
    args = parse_args()
    data = load_trajectory(args.trajectory)
    steps = [s for s in sorted(data) if args.start_step <= s <= args.end_step]
    if not steps:
        raise SystemExit("no trajectory steps in requested range")

    clear_scene()
    setup_scene(args.width, args.height, args.camera_scale)
    scene = bpy.context.scene
    scene.frame_start = args.start_step
    scene.frame_end = args.end_step
    scene.render.fps = 24

    meshes = {
        "thorax": ellipsoid_mesh("Thorax", (0.22, 0.10, 0.11)),
        "abdomen": tapered_mesh("Abdomen", 0.46, 0.09),
        "head": ellipsoid_mesh("Head", (0.09, 0.09, 0.09)),
        "eye": ellipsoid_mesh("Eye", (0.038, 0.032, 0.04), segments=10, rings=7),
        "wing_L": wing_mesh("WingL", 1),
        "wing_R": wing_mesh("WingR", -1),
        "vein_L": wing_vein_mesh("WingVeinsL", 1),
        "vein_R": wing_vein_mesh("WingVeinsR", -1),
        "leg": ellipsoid_mesh("Leg", (0.17, 0.015, 0.015), segments=8, rings=5),
    }
    materials = {
        "body": make_material("Body", (0.07, 0.055, 0.035), roughness=0.5),
        "abdomen": make_material("Abdomen", (0.11, 0.085, 0.05), roughness=0.55),
        "eye": make_material("Eyes", (0.015, 0.01, 0.008), roughness=0.18),
        "leg": make_material("Legs", (0.05, 0.04, 0.028), roughness=0.6),
        "vein": make_material("WingVeins", (0.13, 0.14, 0.15), roughness=0.6),
    }
    wing_material = make_material("Wings", (0.38, 0.46, 0.52), roughness=0.35, alpha=0.30)
    meshes["wing_L"].materials.append(wing_material)
    meshes["wing_R"].materials.append(wing_material)
    meshes["vein_L"].materials.append(materials["vein"])
    meshes["vein_R"].materials.append(materials["vein"])
    meshes["leg"].materials.append(materials["leg"])

    agent_ids = sorted({row["id"] for step in steps for row in data[step]})[: args.agents]
    insects = {agent_id: build_insect(agent_id, meshes, materials, bpy.context.collection) for agent_id in agent_ids}

    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    for step in steps:
        rows = {row["id"]: row for row in data[step] if row["id"] in insects}
        frame = step
        for agent_id, (parent, wing_l, wing_r) in insects.items():
            row = rows.get(agent_id)
            if row is None:
                continue
            parent.location = (row["pos"] - CENTER) * SCALE
            velocity: Vector = row["vel"]
            if velocity.length > 1e-9:
                parent.rotation_quaternion = velocity.to_track_quat("X", "Z")
            parent.keyframe_insert(data_path="location", frame=frame)
            parent.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            for wing, side in ((wing_l, "left"), (wing_r, "right")):
                wing.rotation_euler = (
                    wing_flap_angle(
                        row["time"],
                        agent_id,
                        side,
                        flap_frequency_hz=args.flap_hz,
                        amplitude=0.55,
                        base_angle=0.15,
                        seed=args.seed,
                    ),
                    0.0,
                    math.radians(-12 if side == "left" else 12),
                )
                wing.keyframe_insert(data_path="rotation_euler", frame=frame)

    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.stills:
        still_steps = [int(value) for value in args.stills.split(",") if value.strip()]
        for step in still_steps:
            scene.frame_set(step)
            scene.render.filepath = str(args.output_dir / f"still_{step:06d}.png")
            scene.render.image_settings.file_format = "PNG"
            bpy.ops.render.render(write_still=True)
            print(f"rendered still step={step} -> {scene.render.filepath}")
    elif args.format == "mp4":
        # Blender 5 no longer encodes video internally; render PNG frames and
        # encode with an external ffmpeg when one is available.
        frames_dir = args.output_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(frames_dir / "frame_")
        scene.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(animation=True)
        import shutil
        import subprocess

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            for candidate in (
                Path("C:/msys64/ucrt64/bin/ffmpeg.exe"),
                Path("C:/ffmpeg/bin/ffmpeg.exe"),
            ):
                if candidate.exists():
                    ffmpeg = str(candidate)
                    break
        if ffmpeg is None:
            print(f"ffmpeg not found; PNG frames remain in {frames_dir}")
        else:
            video_path = args.output_dir / "swarm.mp4"
            command = [
                ffmpeg,
                "-y",
                "-framerate",
                str(scene.render.fps),
                "-i",
                str(frames_dir / "frame_%04d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                str(video_path),
            ]
            subprocess.run(command, check=True)
            print(f"encoded video -> {video_path}")
    else:
        frames_dir = args.output_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(frames_dir / "frame_")
        scene.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(animation=True)
        print(f"rendered PNG frames -> {frames_dir}")


if __name__ == "__main__":
    main()
