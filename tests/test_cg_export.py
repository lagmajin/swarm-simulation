from pathlib import Path

import numpy as np
import pytest

import swarm_sim.cg_export as cg_export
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
    assert not (tmp_path / "obj" / ".obj-export-incomplete").exists()
    text = outputs[0].read_text(encoding="utf-8")
    assert text.count("\nv ") == 5  # plus the first vertex at file start
    assert "o agent_0" in text
    assert text.count("\nf ") == 8


def test_export_rejects_frames_with_inconsistent_agent_coverage(tmp_path):
    trajectory = tmp_path / "partial_frame.csv"
    trajectory.write_text(
        "step,agent_id,x,y,z,v_x,v_y,v_z\n"
        "0,0,1,2,3,1,0,0\n"
        "0,1,2,2,3,1,0,0\n"
        "1,0,1.5,2,3,1,0,0\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "obj"

    with pytest.raises(
        ValueError,
        match=r"step 1 agent coverage differs from step 0; missing=\[1\]",
    ):
        export_trajectory_obj(trajectory, output_dir)

    assert not output_dir.exists()


def test_export_stages_each_frame_before_building_the_next(tmp_path, monkeypatch):
    trajectory = tmp_path / "trajectory.csv"
    trajectory.write_text(
        "step,agent_id,x,y,z,v_x,v_y,v_z\n"
        "0,0,1,2,3,1,0,0\n"
        "1,0,2,2,3,1,0,0\n"
        "2,0,3,2,3,1,0,0\n",
        encoding="utf-8",
    )
    original_build = cg_export._step_obj_text
    staged_before_build: list[int] = []

    def tracked_build(agents, radius):
        staged_before_build.append(
            len(list(tmp_path.glob(".step_*.obj.*.tmp")))
        )
        return original_build(agents, radius)

    monkeypatch.setattr(cg_export, "_step_obj_text", tracked_build)

    outputs = export_trajectory_obj(trajectory, tmp_path / "obj")

    assert len(outputs) == 3
    assert staged_before_build == [0, 1, 2]
    assert not list(tmp_path.glob(".step_*.obj.*.tmp"))


def test_export_marks_partial_publication_and_blocks_rerun(tmp_path, monkeypatch):
    trajectory = tmp_path / "trajectory.csv"
    trajectory.write_text(
        "step,agent_id,x,y,z,v_x,v_y,v_z\n"
        "0,0,1,2,3,1,0,0\n"
        "1,0,2,2,3,1,0,0\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "obj"
    output_dir.mkdir()
    (output_dir / "step_000000.obj").write_text("old frame zero\n", encoding="utf-8")
    (output_dir / "step_000001.obj").write_text("old frame one\n", encoding="utf-8")
    original_replace = cg_export.os.replace

    def fail_second_frame(source, destination):
        if Path(destination).name == "step_000001.obj":
            raise OSError("simulated OBJ publication failure")
        return original_replace(source, destination)

    monkeypatch.setattr(cg_export.os, "replace", fail_second_frame)
    with pytest.raises(OSError, match="simulated OBJ publication failure"):
        export_trajectory_obj(trajectory, output_dir)

    marker = output_dir / ".obj-export-incomplete"
    assert marker.is_file()
    assert (output_dir / "step_000000.obj").read_text(encoding="utf-8") != "old frame zero\n"
    assert (output_dir / "step_000001.obj").read_text(encoding="utf-8") == "old frame one\n"
    monkeypatch.setattr(
        cg_export,
        "load_3d_trajectory",
        lambda *_args, **_kwargs: pytest.fail("trajectory loaded before marker check"),
    )
    with pytest.raises(RuntimeError, match="incomplete OBJ export detected"):
        export_trajectory_obj(trajectory, output_dir)


def test_cg_export_public_functions_accept_string_paths(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    trajectory.write_text(
        "step,agent_id,x,y,z,v_x,v_y,v_z\n0,0,1,2,3,1,0,0\n",
        encoding="utf-8",
    )
    assert len(load_3d_trajectory(str(trajectory))) == 1
    output = tmp_path / "single.obj"
    write_step_obj(str(output), [(0, np.zeros(3), np.ones(3))])
    assert output.is_file()
    exported = export_trajectory_obj(str(trajectory), str(tmp_path / "from-string"))
    assert len(exported) == 1
    assert exported[0].is_file()


def test_write_step_obj_handles_zero_velocity(tmp_path):
    output = tmp_path / "frame.obj"
    write_step_obj(
        output,
        [(3, np.array([1.0, 2.0, 3.0]), np.zeros(3))],
        radius=0.25,
    )
    assert "o agent_3" in output.read_text(encoding="utf-8")


def test_write_step_obj_preserves_direction_for_extreme_finite_velocity(tmp_path):
    output = tmp_path / "extreme_velocity.obj"
    write_step_obj(
        output,
        [(0, np.zeros(3), np.array([1e308, 1e308, 0.0]))],
        radius=0.25,
    )
    vertices = [
        [float(component) for component in line.split()[1:]]
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.startswith("v ")
    ]
    # The first and second points are stretched along the normalized velocity.
    assert vertices[0][0] == pytest.approx(vertices[0][1])
    assert vertices[1][0] == pytest.approx(vertices[1][1])
    assert vertices[0][0] > 0
    assert vertices[1][0] < 0


def test_write_step_obj_preserves_sub_micro_unit_geometry(tmp_path):
    output = tmp_path / "tiny.obj"
    radius = 1e-9
    write_step_obj(
        output,
        [(0, np.zeros(3), np.array([1.0, 0.0, 0.0]))],
        radius=radius,
    )
    vertices = np.array(
        [
            [float(component) for component in line.split()[1:]]
            for line in output.read_text(encoding="utf-8").splitlines()
            if line.startswith("v ")
        ]
    )
    assert vertices[0, 0] == pytest.approx(2.0 * radius, rel=1e-14)
    assert vertices[2, 2] == pytest.approx(radius, rel=1e-14)
    assert np.any(vertices != 0.0)


def test_write_step_obj_keeps_previous_file_when_atomic_replace_fails(tmp_path, monkeypatch):
    output = tmp_path / "frame.obj"
    output.write_text("previous frame\n", encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(cg_export.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        write_step_obj(output, [(0, np.zeros(3), np.ones(3))])

    assert output.read_text(encoding="utf-8") == "previous frame\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["frame.obj"]


def test_load_3d_trajectory_rejects_2d_csv(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    trajectory.write_text(
        "step,agent_id,x,y,v_x,v_y\n0,0,1,2,1,0\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="must contain columns"):
        load_3d_trajectory(trajectory)


def test_load_3d_trajectory_reports_path_for_missing_file(tmp_path):
    trajectory = tmp_path / "missing.csv"
    with pytest.raises(ValueError, match=r"cannot read trajectory .*missing\.csv"):
        load_3d_trajectory(trajectory)


def test_load_3d_trajectory_reports_invalid_utf8(tmp_path):
    trajectory = tmp_path / "invalid_utf8.csv"
    trajectory.write_bytes(
        b"step,agent_id,x,y,z,v_x,v_y,v_z\n\xff\n"
    )
    with pytest.raises(ValueError, match=r"trajectory .*invalid_utf8\.csv is not valid UTF-8"):
        load_3d_trajectory(trajectory)


def test_load_3d_trajectory_trims_header_whitespace(tmp_path):
    trajectory = tmp_path / "spaced_header.csv"
    trajectory.write_text(
        " step , agent_id , x , y , z , v_x , v_y , v_z \n"
        "0,3,1,2,3,1,0,0\n",
        encoding="utf-8",
    )
    grouped = load_3d_trajectory(trajectory)
    assert list(grouped) == [0]
    assert grouped[0][0][0] == 3


def test_load_3d_trajectory_accepts_utf8_bom(tmp_path):
    trajectory = tmp_path / "bom.csv"
    trajectory.write_text(
        "step,agent_id,x,y,z,v_x,v_y,v_z\n0,3,1,2,3,1,0,0\n",
        encoding="utf-8-sig",
    )
    grouped = load_3d_trajectory(trajectory)
    assert list(grouped) == [0]
    assert grouped[0][0][0] == 3


def test_load_3d_trajectory_skips_blank_lines_between_samples(tmp_path):
    trajectory = tmp_path / "blank_lines.csv"
    trajectory.write_text(
        "step,agent_id,x,y,z,v_x,v_y,v_z\n"
        "0,0,1,2,3,1,0,0\n"
        "\n"
        "   \n"
        "1,0,2,2,3,1,0,0\n",
        encoding="utf-8",
    )
    grouped = load_3d_trajectory(trajectory)
    assert sorted(grouped) == [0, 1]
    assert grouped[0][0][0] == grouped[1][0][0] == 0


def test_load_3d_trajectory_rejects_headers_duplicate_after_trimming(tmp_path):
    trajectory = tmp_path / "trimmed_duplicate.csv"
    trajectory.write_text(
        "step, step ,agent_id,x,y,z,v_x,v_y,v_z\n"
        "0,0,3,1,2,3,1,0,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="header contains duplicate columns"):
        load_3d_trajectory(trajectory)


@pytest.mark.parametrize("radius", [0.0, -0.1, float("nan"), float("inf"), True])
def test_write_step_obj_rejects_invalid_radius(tmp_path, radius):
    with pytest.raises(ValueError, match="radius must be finite and positive"):
        write_step_obj(tmp_path / "bad.obj", [], radius=radius)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            "0,0,1,2,3,1,0,0\n0,0,2,3,4,0,1,0",
            "duplicates agent 0 at step 0",
        ),
        (
            "0,0,nan,2,3,1,0,0",
            "non-finite numeric x",
        ),
        (
            "0,0,1,2,3,1,invalid,0",
            "invalid numeric v_y",
        ),
        (
            "-1,0,1,2,3,1,0,0",
            "negative step or agent_id",
        ),
        (
            "0.5,0,1,2,3,1,0,0",
            "invalid integer step or agent_id",
        ),
        (
            "0,2.5,1,2,3,1,0,0",
            "invalid integer step or agent_id",
        ),
    ],
)
def test_load_3d_trajectory_rejects_invalid_samples(tmp_path, rows, message):
    trajectory = tmp_path / "invalid.csv"
    trajectory.write_text(
        "step,agent_id,x,y,z,v_x,v_y,v_z\n" + rows + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        load_3d_trajectory(trajectory)


def test_load_3d_trajectory_accepts_zero_padded_integer_fields(tmp_path):
    trajectory = tmp_path / "padded_ids.csv"
    trajectory.write_text(
        "step,agent_id,x,y,z,v_x,v_y,v_z\n"
        "0002,0007,1,2,3,1,0,0\n",
        encoding="utf-8",
    )

    grouped = load_3d_trajectory(trajectory)

    assert list(grouped) == [2]
    assert grouped[2][0][0] == 7


@pytest.mark.parametrize(
    ("position", "velocity", "message"),
    [
        (np.array([0.0, 1.0]), np.zeros(3), "must each have 3 components"),
        (np.array([0.0, float("nan"), 1.0]), np.zeros(3), "must be finite"),
    ],
)
def test_write_step_obj_rejects_invalid_agent_vectors(tmp_path, position, velocity, message):
    with pytest.raises(ValueError, match=message):
        write_step_obj(tmp_path / "bad.obj", [(0, position, velocity)])


@pytest.mark.parametrize(
    ("agents", "message"),
    [
        (
            [
                (4, np.zeros(3), np.ones(3)),
                (4, np.ones(3), np.ones(3)),
            ],
            "duplicate agent_id 4",
        ),
        ([(-1, np.zeros(3), np.ones(3))], "agent_id must be non-negative"),
        ([(1.5, np.zeros(3), np.ones(3))], "agent_id must be an integer"),
        ([(True, np.zeros(3), np.ones(3))], "agent_id must be an integer"),
    ],
)
def test_write_step_obj_rejects_invalid_agent_ids(tmp_path, agents, message):
    with pytest.raises(ValueError, match=message):
        write_step_obj(tmp_path / "bad.obj", agents)


def test_write_step_obj_rejects_overflowed_generated_vertices(tmp_path):
    output = tmp_path / "overflow.obj"
    with pytest.raises(ValueError, match="generated OBJ vertices are non-finite"):
        write_step_obj(
            output,
            [(0, np.array([0.0, 0.0, 0.0]), np.ones(3))],
            radius=1e308,
        )
    assert not output.exists()


def test_export_trajectory_obj_validates_all_frames_before_writing(tmp_path):
    trajectory = tmp_path / "late_overflow.csv"
    trajectory.write_text(
        "step,agent_id,x,y,z,v_x,v_y,v_z\n"
        "0,0,0,0,0,1,0,0\n"
        "1,0,1e308,0,0,1,0,0\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "frames"
    with pytest.raises(ValueError, match="generated OBJ vertices are non-finite"):
        export_trajectory_obj(trajectory, output_dir, radius=1e308)
    assert not output_dir.exists()


@pytest.mark.parametrize(
    "row",
    [
        "0,0,1,2,3,1,0",  # too few values
        "0,0,1,2,3,1,0,0,extra",  # too many values
    ],
)
def test_load_3d_trajectory_rejects_wrong_row_width(tmp_path, row):
    trajectory = tmp_path / "wrong_width.csv"
    trajectory.write_text(
        "step,agent_id,x,y,z,v_x,v_y,v_z\n" + row + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="row 2 has a different number of values"):
        load_3d_trajectory(trajectory)


@pytest.mark.parametrize(
    ("header", "row", "message"),
    [
        (
            "step,agent_id,x,y,z,v_x,v_y,v_z,x",
            "0,0,1,2,3,1,0,0,1",
            "header contains duplicate columns",
        ),
        (
            "step,agent_id,x,y,z,v_x,v_y,",
            "0,0,1,2,3,1,0,0",
            "header contains an empty column name",
        ),
    ],
)
def test_load_3d_trajectory_rejects_malformed_headers(tmp_path, header, row, message):
    trajectory = tmp_path / "bad_header.csv"
    trajectory.write_text(header + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_3d_trajectory(trajectory)
