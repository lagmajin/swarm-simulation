import importlib.util
import re
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "blender_render_flight.py"


def valid_args():
    return Namespace(
        agents=40,
        start_step=0,
        end_step=59,
        width=960,
        height=540,
        seed=0,
        camera_scale=1.0,
        flap_hz=None,
        mosquito_fraction=0.35,
    )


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


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("agents", 0, "--agents must be positive"),
        ("start_step", -1, "--start-step must be non-negative"),
        ("end_step", -1, "--end-step must be greater than or equal"),
        ("width", 0, "--width and --height must be positive"),
        ("camera_scale", 0.0, "--camera-scale must be finite and positive"),
        ("flap_hz", float("nan"), "--flap-hz must be finite and non-negative"),
        (
            "mosquito_fraction",
            1.1,
            "--mosquito-fraction must be finite and in [0, 1]",
        ),
    ],
)
def test_blender_cli_rejects_invalid_render_options(
    monkeypatch, field, value, message
):
    module = load_blender_script(monkeypatch)
    args = valid_args()
    setattr(args, field, value)

    with pytest.raises(SystemExit, match=re.escape(message)):
        module.validate_args(args)


def test_blender_cli_accepts_valid_render_options(monkeypatch):
    module = load_blender_script(monkeypatch)

    module.validate_args(valid_args())


@pytest.mark.parametrize(
    "value", ["", " ", "1,,2", "1,nope", "-1", "9" * 5000]
)
def test_blender_stills_rejects_malformed_step_lists(monkeypatch, value):
    module = load_blender_script(monkeypatch)

    with pytest.raises(
        SystemExit,
        match="--stills must be a comma-separated list of non-negative steps",
    ):
        module.parse_still_steps(value)


def test_blender_stills_rejects_duplicate_steps(monkeypatch):
    module = load_blender_script(monkeypatch)

    with pytest.raises(SystemExit, match="--stills must not contain duplicates"):
        module.parse_still_steps("2,3,2")


def test_blender_stills_must_exist_in_selected_trajectory_range(monkeypatch):
    module = load_blender_script(monkeypatch)

    with pytest.raises(SystemExit, match="outside the selected trajectory range"):
        module.validate_still_steps([2, 4], [2, 3])


def test_blender_stills_accept_valid_selected_steps(monkeypatch):
    module = load_blender_script(monkeypatch)

    still_steps = module.parse_still_steps("3, 5")
    module.validate_still_steps(still_steps, [2, 3, 5])


def test_agent_frame_coverage_rejects_missing_selected_sample(monkeypatch):
    module = load_blender_script(monkeypatch)
    frames = {
        0: [{"id": 1}, {"id": 2}],
        1: [{"id": 1}],
    }

    with pytest.raises(
        ValueError,
        match="trajectory step 1 is missing 1 selected agent\\(s\\): 2",
    ):
        module.validate_agent_frame_coverage([0, 1], frames, agent_limit=2)


def test_agent_frame_coverage_accepts_complete_selected_tracks(monkeypatch):
    module = load_blender_script(monkeypatch)
    frames = {
        0: [{"id": 1}, {"id": 2}],
        1: [{"id": 2}, {"id": 1}],
    }

    module.validate_agent_frame_coverage([0, 1], frames, agent_limit=2)


@pytest.mark.parametrize(
    ("steps", "expected"),
    [
        ([4, 7, 10], (4, 10)),
        ([9], (9, 9)),
    ],
)
def test_selected_frame_range_uses_available_steps(monkeypatch, steps, expected):
    module = load_blender_script(monkeypatch)

    assert module.selected_frame_range(steps) == expected


def test_selected_frame_range_rejects_empty_steps(monkeypatch):
    module = load_blender_script(monkeypatch)

    with pytest.raises(ValueError, match="selected trajectory steps must not be empty"):
        module.selected_frame_range([])


def test_prepare_output_dir_creates_requested_directory(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    output = tmp_path / "nested" / "renders"

    prepared = module.prepare_output_dir(output)

    assert prepared == output.resolve()
    assert prepared.is_dir()


def test_prepare_output_dir_rejects_path_occupied_by_file(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    output = tmp_path / "render-output"
    output.write_text("not a directory", encoding="utf-8")

    with pytest.raises(SystemExit, match="cannot prepare output directory"):
        module.prepare_output_dir(output)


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


@pytest.mark.parametrize(
    ("header", "row"),
    [
        ("step,time,x,y,z,v_x,v_y", "0,0.0,1,2,3,4,5"),
        ("step,time,x,y,v_x,v_y,v_z", "0,0.0,1,2,3,4,5"),
    ],
)
def test_predator_trajectory_requires_z_columns_as_pair(
    tmp_path, monkeypatch, header, row
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "predator.csv"
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match="predator trajectory must contain both 'z' and 'v_z' columns, or neither",
    ):
        module.load_predator_trajectory(path)


@pytest.mark.parametrize(
    ("header", "row"),
    [
        ("step,time,x,y,v_x,v_y", "0,0.0,1,2,3,4"),
        ("step,time,x,y,z,v_x,v_y,v_z", "0,0.0,1,2,3,4,5,6"),
    ],
)
def test_predator_trajectory_accepts_consistent_dimensions(
    tmp_path, monkeypatch, header, row
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "predator.csv"
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")

    assert 0 in module.load_predator_trajectory(path)


@pytest.mark.parametrize(
    ("loader_name", "header", "row", "message"),
    [
        (
            "load_trajectory",
            "step,time,agent_id,x,y,z,v_x,v_y,v_z",
            "-1,0.0,1,1,2,3,4,5,6",
            "trajectory row 2 has negative step -1",
        ),
        (
            "load_trajectory",
            "step,time,agent_id,x,y,z,v_x,v_y,v_z",
            "0,0.0,-1,1,2,3,4,5,6",
            "trajectory row 2 has negative agent_id -1",
        ),
        (
            "load_predator_trajectory",
            "step,time,x,y,v_x,v_y",
            "-1,0.0,1,2,3,4",
            "predator trajectory row 2 has negative step -1",
        ),
    ],
)
def test_blender_trajectory_loaders_reject_negative_identifiers(
    tmp_path, monkeypatch, loader_name, header, row, message
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(message)):
        getattr(module, loader_name)(path)


@pytest.mark.parametrize(
    ("loader_name", "header", "row", "source"),
    [
        (
            "load_trajectory",
            "step,time,agent_id,x,y,z,v_x,v_y,v_z",
            "0,0.0,1,1,2,3,4,5",
            "trajectory",
        ),
        (
            "load_trajectory",
            "step,time,agent_id,x,y,z,v_x,v_y,v_z",
            "0,0.0,1,1,2,3,4,5,6,extra",
            "trajectory",
        ),
        (
            "load_predator_trajectory",
            "step,time,x,y,v_x,v_y",
            "0,0.0,1,2,3",
            "predator trajectory",
        ),
        (
            "load_predator_trajectory",
            "step,time,x,y,v_x,v_y",
            "0,0.0,1,2,3,4,extra",
            "predator trajectory",
        ),
    ],
)
def test_blender_trajectory_loaders_reject_wrong_row_width(
    tmp_path, monkeypatch, loader_name, header, row, source
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=re.escape(f"{source} row 2 has a different number of values than the header"),
    ):
        getattr(module, loader_name)(path)


@pytest.mark.parametrize(
    ("loader_name", "csv_text"),
    [
        (
            "load_trajectory",
            "step,time,agent_id,x,y,z,v_x,v_y,v_z\n0,0.0,1,1,2,3,4,5,6\n",
        ),
        (
            "load_predator_trajectory",
            "step,time,x,y,v_x,v_y\n0,0.0,1,2,3,4\n",
        ),
    ],
)
def test_blender_trajectory_loaders_accept_utf8_bom(
    tmp_path, monkeypatch, loader_name, csv_text
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(csv_text, encoding="utf-8-sig")

    frames = getattr(module, loader_name)(path)

    assert 0 in frames


def test_swarm_trajectory_ignores_blank_lines_between_records(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(
        "step,time,agent_id,x,y,z,v_x,v_y,v_z\n"
        "0,0.0,1,1,2,3,4,5,6\n"
        "\n"
        "1,0.1,1,2,3,4,5,6,7\n",
        encoding="utf-8",
    )

    frames = module.load_trajectory(path)

    assert sorted(frames) == [0, 1]


@pytest.mark.parametrize(
    ("loader_name", "header"),
    [
        ("load_trajectory", b"step,time,agent_id,x,y,z,v_x,v_y,v_z\n"),
        ("load_predator_trajectory", b"step,time,x,y,v_x,v_y\n"),
    ],
)
def test_blender_trajectory_loaders_report_invalid_utf8(
    tmp_path, monkeypatch, loader_name, header
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "invalid-utf8.csv"
    path.write_bytes(header + b"\xff\n")

    with pytest.raises(
        ValueError,
        match=re.escape(f"{'predator trajectory' if loader_name.startswith('load_predator') else 'trajectory'} {path} is not valid UTF-8"),
    ):
        getattr(module, loader_name)(path)


@pytest.mark.parametrize(
    ("loader_name", "source"),
    [
        ("load_trajectory", "swarm"),
        ("load_predator_trajectory", "predator"),
    ],
)
def test_blender_trajectory_loaders_report_open_errors(
    tmp_path, monkeypatch, loader_name, source
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "missing.csv"

    with pytest.raises(
        ValueError, match=re.escape(f"cannot read {source} trajectory {path}:")
    ):
        getattr(module, loader_name)(path)


def test_csv_row_iterator_normalizes_midstream_io_errors(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"

    class BrokenReader:
        def __iter__(self):
            yield {"step": "0"}
            raise OSError("device read failed")

    reader = BrokenReader()

    with pytest.raises(
        ValueError,
        match=re.escape(f"cannot read trajectory trajectory {path}: device read failed"),
    ):
        list(module._iter_csv_rows(reader, path, "trajectory"))


@pytest.mark.parametrize(
    ("loader_name", "header", "rows", "source"),
    [
        (
            "load_trajectory",
            "step,time,agent_id,x,y,z,v_x,v_y,v_z",
            "0,1.0,1,1,2,3,4,5,6\n1,0.5,1,1,2,3,4,5,6\n",
            "swarm",
        ),
        (
            "load_predator_trajectory",
            "step,time,x,y,v_x,v_y",
            "0,1.0,1,2,3,4\n1,0.5,1,2,3,4\n",
            "predator",
        ),
    ],
)
def test_blender_trajectory_loaders_reject_nonincreasing_times(
    tmp_path, monkeypatch, loader_name, header, rows, source
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(f"{header}\n{rows}", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"{source} trajectory times must increase with step: "
            "step 0 has 1.0, step 1 has 0.5"
        ),
    ):
        getattr(module, loader_name)(path)


@pytest.mark.parametrize(
    ("loader_name", "header", "row", "message"),
    [
        (
            "load_trajectory",
            "step,time,agent_id,x,y,z,v_x,v_y,v_z,x",
            "0,0.0,1,1,2,3,4,5,6,1",
            "trajectory header contains duplicate columns: \\['x'\\]",
        ),
        (
            "load_predator_trajectory",
            "step,time,x,y,v_x,v_y,x",
            "0,0.0,1,2,3,4,1",
            "predator trajectory header contains duplicate columns: \\['x'\\]",
        ),
    ],
)
def test_blender_trajectory_loaders_reject_duplicate_headers(
    tmp_path, monkeypatch, loader_name, header, row, message
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        getattr(module, loader_name)(path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("x", "nan", "trajectory row 2 has non-finite numeric x"),
        ("v_z", "bad", "trajectory row 2 has invalid numeric v_z"),
    ],
)
def test_swarm_trajectory_rejects_invalid_numeric_values(
    tmp_path, monkeypatch, field, value, message
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    fields = ["step", "time", "agent_id", "x", "y", "z", "v_x", "v_y", "v_z"]
    values = ["0", "0.0", "1", "1", "2", "3", "4", "5", "6"]
    values[fields.index(field)] = value
    path.write_text(",".join(fields) + "\n" + ",".join(values) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        module.load_trajectory(path)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("step", "trajectory row 2 has invalid integer step 'bad'"),
        ("agent_id", "trajectory row 2 has invalid integer agent_id 'bad'"),
    ],
)
def test_swarm_trajectory_reports_invalid_integer_fields(
    tmp_path, monkeypatch, field, message
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    fields = ["step", "time", "agent_id", "x", "y", "z", "v_x", "v_y", "v_z"]
    values = ["0", "0.0", "1", "1", "2", "3", "4", "5", "6"]
    values[fields.index(field)] = "bad"
    path.write_text(",".join(fields) + "\n" + ",".join(values) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(message)):
        module.load_trajectory(path)


def test_swarm_trajectory_rejects_inconsistent_times_within_a_frame(
    tmp_path, monkeypatch
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(
        "step,time,agent_id,x,y,z,v_x,v_y,v_z\n"
        "0,0.0,1,1,2,3,4,5,6\n"
        "0,0.01,2,2,3,4,5,6,7\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="trajectory step 0 has inconsistent times"):
        module.load_trajectory(path)


def test_swarm_trajectory_rejects_unknown_recorded_species(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,z,v_x,v_y,v_z\n"
        "0,0.0,1,butterfly,1,2,3,4,5,6\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="trajectory row 2 has unknown species 'butterfly'",
    ):
        module.load_trajectory(path)


def test_swarm_trajectory_rejects_unknown_recorded_role(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(
        "step,time,agent_id,role,x,y,z,v_x,v_y,v_z\n"
        "0,0.0,1,supervisor,1,2,3,4,5,6\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="trajectory row 2 has unknown role 'supervisor'",
    ):
        module.load_trajectory(path)


def test_swarm_trajectory_rejects_species_change_for_agent(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,z,v_x,v_y,v_z\n"
        "0,0.0,1,fly,1,2,3,4,5,6\n"
        "1,0.1,1,mosquito,1,2,3,4,5,6\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="trajectory row 3 changes species for agent 1: 'fly' to 'mosquito'",
    ):
        module.load_trajectory(path)


def test_swarm_trajectory_rejects_invalid_role_transition(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(
        "step,time,agent_id,role,x,y,z,v_x,v_y,v_z\n"
        "0,0.0,1,follower,1,2,3,4,5,6\n"
        "1,0.1,1,leader,1,2,3,4,5,6\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="trajectory row 3 has invalid role transition for agent 1: "
        "'follower' to 'leader'",
    ):
        module.load_trajectory(path)


def test_swarm_trajectory_accepts_leader_removal_transition(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(
        "step,time,agent_id,role,x,y,z,v_x,v_y,v_z\n"
        "0,0.0,1,leader,1,2,3,4,5,6\n"
        "1,0.1,1,removed_leader,1,2,3,4,5,6\n",
        encoding="utf-8",
    )

    frames = module.load_trajectory(path)

    assert frames[0][0]["role"] == "leader"
    assert frames[1][0]["role"] == "removed_leader"


def test_swarm_trajectory_checks_role_transitions_by_step_not_csv_order(
    tmp_path, monkeypatch
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(
        "step,time,agent_id,role,x,y,z,v_x,v_y,v_z\n"
        "1,0.1,1,removed_leader,1,2,3,4,5,6\n"
        "0,0.0,1,leader,1,2,3,4,5,6\n",
        encoding="utf-8",
    )

    frames = module.load_trajectory(path)

    assert frames[0][0]["role"] == "leader"
    assert frames[1][0]["role"] == "removed_leader"


def test_swarm_trajectory_rejects_duplicate_agent_in_a_frame(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "trajectory.csv"
    path.write_text(
        "step,time,agent_id,x,y,z,v_x,v_y,v_z\n"
        "0,0.0,1,1,2,3,4,5,6\n"
        "0,0.0,1,2,3,4,5,6,7\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match="trajectory step 0 duplicates agent_id 1"
    ):
        module.load_trajectory(path)


def test_predator_trajectory_rejects_nonfinite_position(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "predator.csv"
    path.write_text(
        "step,time,x,y,v_x,v_y\n"
        "0,0.0,1,inf,3,4\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="predator trajectory row 2 has non-finite numeric y",
    ):
        module.load_predator_trajectory(path)


def test_predator_track_must_cover_every_selected_swarm_step(monkeypatch):
    module = load_blender_script(monkeypatch)

    with pytest.raises(
        ValueError,
        match="predator trajectory is missing 2 selected step\\(s\\): 3, 4",
    ):
        module.validate_predator_frames([2, 3, 4], {2: {}})


def test_predator_track_accepts_exact_selected_step_coverage(monkeypatch):
    module = load_blender_script(monkeypatch)

    module.validate_predator_frames([2, 3], {2: {}, 3: {}})


def test_predator_track_accepts_exact_coverage_for_selected_subset(monkeypatch):
    module = load_blender_script(monkeypatch)

    module.validate_predator_frames([2, 3], {1: {}, 2: {}, 3: {}, 4: {}})


def test_predator_track_rejects_timestamp_mismatch(monkeypatch):
    module = load_blender_script(monkeypatch)
    predator_frames = {2: {"time": 0.25}}
    swarm_frames = {2: [{"time": 0.5}]}

    with pytest.raises(
        ValueError,
        match="predator trajectory step 2 has time 0.25; swarm trajectory time is 0.5",
    ):
        module.validate_predator_frames([2], predator_frames, swarm_frames)


def test_predator_track_accepts_timestamp_within_frame_tolerance(monkeypatch):
    module = load_blender_script(monkeypatch)
    predator_frames = {2: {"time": 0.5 + 5e-10}}
    swarm_frames = {2: [{"time": 0.5}]}

    module.validate_predator_frames([2], predator_frames, swarm_frames)


def test_predator_preflight_is_optional(monkeypatch):
    module = load_blender_script(monkeypatch)

    assert module.load_selected_predator_frames(None, [0], {0: [{"time": 0.0}]}) is None


def test_predator_preflight_loads_and_validates_before_render_setup(
    tmp_path, monkeypatch
):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "predator.csv"
    path.write_text(
        "step,time,x,y,v_x,v_y\n"
        "0,0.0,1,2,3,4\n",
        encoding="utf-8",
    )

    frames = module.load_selected_predator_frames(
        path, [0], {0: [{"time": 0.0}]}
    )

    assert frames is not None
    assert frames[0]["time"] == pytest.approx(0.0)


def test_predator_preflight_rejects_misaligned_input(tmp_path, monkeypatch):
    module = load_blender_script(monkeypatch)
    path = tmp_path / "predator.csv"
    path.write_text(
        "step,time,x,y,v_x,v_y\n"
        "0,1.0,1,2,3,4\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="swarm trajectory time is 0.0"):
        module.load_selected_predator_frames(
            path, [0], {0: [{"time": 0.0}]}
        )
