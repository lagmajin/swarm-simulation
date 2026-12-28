"""Blender API integration: import frame-indexed XYZ swarm CSV.

blender --background --python scripts/blender_import_motion_bake.py -- input.csv output.blend
Direction is mapped to the instance's local +Z axis. CSV frame zero maps to frame 1.
"""
import argparse
import csv
import math
from pathlib import Path
import sys

def load_bake(path):
    columns = "frame,time_seconds,id,x,y,z,dir_x,dir_y,dir_z".split(",")
    frames = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise ValueError("Unsupported bake CSV header")
        for row in reader:
            if None in row or any(row[c] is None or not row[c].strip() for c in columns):
                raise ValueError("Missing or extra CSV fields")
            values = [float(row[c]) for c in columns]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Non-finite value")
            frame, time, ident = values[:3]
            if frame < 0 or not frame.is_integer() or ident < 1 or not ident.is_integer():
                raise ValueError("Invalid frame or ID")
            group = frames.setdefault(int(frame), {"time": time, "points": {}})
            if time != group["time"] or int(ident) in group["points"]:
                raise ValueError("Duplicate ID or inconsistent time")
            length = math.hypot(*values[6:9])
            if length < 1e-12:
                raise ValueError("Zero direction")
            group["points"][int(ident)] = (
                values[3:6], tuple(v / length for v in values[6:9]))
    keys = sorted(frames)
    if len(keys) < 2 or keys != list(range(len(keys))):
        raise ValueError("Need consecutive frames starting at zero, at least two")
    ids = set(frames[0]["points"])
    dt = frames[1]["time"] - frames[0]["time"]
    if dt <= 0 or abs(frames[0]["time"]) > 1e-9:
        raise ValueError("Invalid time origin or step")
    for frame, group in frames.items():
        if set(group["points"]) != ids or not math.isclose(group["time"], frame * dt, abs_tol=1e-8):
            raise ValueError("IDs or frame timing changed")
    return frames, 1.0 / dt


def import_bake(path):
    frames, fps = load_bake(path)  # Validate before mutating the scene.
    import bpy
    from mathutils import Vector

    collection = bpy.data.collections.new("Motion Swarm")
    bpy.context.scene.collection.children.link(collection)
    # A small arrow-shaped mesh, shared by all animated objects.
    mesh = bpy.data.meshes.new("Swarm Arrow")
    mesh.from_pydata(
        [(-.15, -.15, 0), (.15, -.15, 0), (.15, .15, 0), (-.15, .15, 0), (0, 0, .7)],
        [], [(0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
    objects = {}
    for ident in sorted(frames[0]["points"]):
        obj = bpy.data.objects.new(f"Swarm_{ident:06d}", mesh)
        collection.objects.link(obj)
        obj["swarm_id"] = ident
        obj.rotation_mode = "QUATERNION"
        objects[ident] = obj
    previous = {}
    for frame in sorted(frames):
        for ident, (position, direction) in frames[frame]["points"].items():
            obj = objects[ident]
            rotation = Vector(direction).to_track_quat("Z", "Y")
            if ident in previous and rotation.dot(previous[ident]) < 0:
                rotation.negate()
            previous[ident] = rotation.copy()
            obj.location = position
            obj.rotation_quaternion = rotation
            obj.keyframe_insert("location", frame=frame + 1)
            obj.keyframe_insert("rotation_quaternion", frame=frame + 1)
    scene = bpy.context.scene
    scene.render.fps = max(1, round(fps))
    scene.render.fps_base = scene.render.fps / fps
    scene.frame_start, scene.frame_end = 1, len(frames)
    scene.frame_set(1)
    return objects


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.output.exists():
        raise FileExistsError(args.output)
    import_bake(args.input)
    import bpy
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.output.resolve()))
