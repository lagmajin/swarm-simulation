"""Run inside Blender (not pytest): integration check of the Blender Python API."""
import importlib.util
from pathlib import Path
import tempfile

import bpy
from mathutils import Vector

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("motion_import", root / "scripts/blender_import_motion_bake.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
with tempfile.TemporaryDirectory() as temp:
    path = Path(temp) / "bake.csv"
    path.write_text(
        "frame,time_seconds,id,x,y,z,dir_x,dir_y,dir_z\n"
        "0,0,1,1,2,3,1,0,0\n0,0,2,4,5,6,0,1,0\n"
        "1,0.04,1,2,3,4,0,0,1\n1,0.04,2,5,6,7,-1,0,0\n")
    objects = module.import_bake(path)
    assert objects[1].data is objects[2].data
    assert bpy.context.scene.frame_start == 1 and bpy.context.scene.frame_end == 2
    assert abs(bpy.context.scene.render.fps / bpy.context.scene.render.fps_base - 25) < 1e-6
    frames, _ = module.load_bake(path)
    for frame, group in frames.items():
        bpy.context.scene.frame_set(frame + 1)
        for ident, (position, direction) in group["points"].items():
            obj = objects[ident]
            assert (obj.location - Vector(position)).length < 1e-6
            assert ((obj.rotation_quaternion @ Vector((0, 0, 1))) - Vector(direction)).length < 1e-6
    path.write_text(path.read_text().replace("1,0.04,2,", "1,0.04,1,"))
    count = len(bpy.data.objects)
    try:
        module.import_bake(path)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate ID accepted")
    assert len(bpy.data.objects) == count
print("PASS: shared mesh, IDs, FPS, frame mapping, positions, directions, invalid-input atomicity")
