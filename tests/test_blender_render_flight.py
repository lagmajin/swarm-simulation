import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "blender_render_flight.py"


def load_blender_script(monkeypatch):
    bpy_stub = ModuleType("bpy")
    bpy_stub.types = SimpleNamespace()
    mathutils_stub = ModuleType("mathutils")
    mathutils_stub.Vector = lambda values: tuple(values)
    monkeypatch.setitem(sys.modules, "bpy", bpy_stub)
    monkeypatch.setitem(sys.modules, "mathutils", mathutils_stub)

    spec = importlib.util.spec_from_file_location("blender_render_flight_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_predator_trajectory_rejects_duplicate_steps(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "predator.csv"
    path.write_text(
        "step,time,x,y,v_x,v_y\n"
        "0,0.0,1,2,3,4\n"
        "0,0.1,5,6,7,8\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="predator trajectory duplicates step 0"):
        module.load_predator_trajectory(path)
