import numpy as np
import pytest

from swarm_sim.cg_export import export_trajectory_obj, load_3d_trajectory, write_step_obj


def test_export_trajectory_obj_writes_steps_and_faces(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    trajectory.write_text(
        "run_id,step,time,agent_id,x,y,z,v_x,v_y,v_z\n"
        "seed0,0,0.0,0,1,2,3,1,0,0\n"
        "seed0,1,0.1,0,2,2,3,0,1,0\n",
        encoding="utf-8",
    )
    outputs = export_trajectory_obj(trajectory, tmp_path / "obj")
    assert [output.name for output in outputs] == ["step_000000.obj", "step_000001.obj"]
    text = outputs[0].read_text(encoding="utf-8")
    assert text.count("\nv ") == 5  # plus the first vertex at file start
    assert "o agent_0" in text
    assert text.count("\nf ") == 8


def test_write_step_obj_handles_zero_velocity(tmp_path):
    output = tmp_path / "frame.obj"
    write_step_obj(
        output,
        [(3, np.array([1.0, 2.0, 3.0]), np.zeros(3))],
        radius=0.25,
    )
    assert "o agent_3" in output.read_text(encoding="utf-8")


def test_load_3d_trajectory_rejects_2d_csv(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    trajectory.write_text(
        "step,agent_id,x,y,v_x,v_y\n0,0,1,2,1,0\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="must contain columns"):
        load_3d_trajectory(trajectory)
