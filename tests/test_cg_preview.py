import csv
import struct
from argparse import Namespace
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from swarm_sim import cg_preview
from swarm_sim.cg_preview import render_flight_preview

FLIGHT_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "run_flight_experiment.py"
)
flight_spec = importlib.util.spec_from_file_location(
    "run_flight_experiment_for_preview_test", FLIGHT_SCRIPT
)
flight_module = importlib.util.module_from_spec(flight_spec)
flight_spec.loader.exec_module(flight_module)
PREVIEW_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "render_flight_preview.py"
)
preview_spec = importlib.util.spec_from_file_location(
    "render_flight_preview_cli_test", PREVIEW_SCRIPT
)
preview_module = importlib.util.module_from_spec(preview_spec)
preview_spec.loader.exec_module(preview_module)


def write_trajectory(path: Path, dimensions: int = 3) -> None:
    axes = ("x", "y", "z")[:dimensions]
    header = ["step", "time", "agent_id", "species", *axes]
    header.extend(f"v_{axis}" for axis in axes)
    rows = [
        ["0", "0.0", "0", "fly", *["1"] * dimensions, *["1"] * dimensions],
        ["0", "0.0", "1", "mosquito", *["2"] * dimensions, *["0"] * dimensions],
        ["1", "0.1", "0", "fly", *["1.5"] * dimensions, *["1"] * dimensions],
        ["1", "0.1", "1", "mosquito", *["2.5"] * dimensions, *["0"] * dimensions],
    ]
    path.write_text(
        "\n".join(
            [",".join(header), *(",".join(row) for row in rows), ""]
        ),
        encoding="utf-8",
    )


def write_predator(path: Path, dimensions: int = 3) -> None:
    axes = ("x", "y", "z")[:dimensions]
    header = ["step", "time", *axes, *(f"v_{axis}" for axis in axes)]
    row = ["0", "0.0", *["3"] * dimensions, *["0"] * dimensions]
    path.write_text(",".join(header) + "\n" + ",".join(row) + "\n", encoding="utf-8")


def png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


def test_spatial_bounds_keep_finite_center_for_large_same_sign_coordinates():
    class Axis:
        def __init__(self):
            self.limits = []

        def set_xlim(self, lower, upper):
            self.limits.append((lower, upper))

        def set_ylim(self, lower, upper):
            self.limits.append((lower, upper))

        def set_aspect(self, *_args, **_kwargs):
            pass

    axis = Axis()
    positions = np.asarray([[1.6e308, 1.6e308], [1.7e308, 1.7e308]])

    cg_preview._set_spatial_bounds(axis, positions, dimensions=2)

    assert len(axis.limits) == 2
    assert all(np.isfinite(limit).all() for limit in axis.limits)
    assert axis.limits[0][0] < 1.6e308 < 1.7e308 < axis.limits[0][1]


def test_spatial_bounds_keep_finite_limits_for_large_opposite_sign_coordinates():
    class Axis:
        def __init__(self):
            self.limits = []

        def set_xlim(self, lower, upper):
            self.limits.append((lower, upper))

        def set_ylim(self, lower, upper):
            self.limits.append((lower, upper))

        def set_aspect(self, *_args, **_kwargs):
            pass

    axis = Axis()
    positions = np.asarray([[-1.7e308, -1.7e308], [1.7e308, 1.7e308]])

    cg_preview._set_spatial_bounds(axis, positions, dimensions=2)

    assert len(axis.limits) == 2
    assert all(np.isfinite(limit).all() for limit in axis.limits)
    assert axis.limits[0][0] <= -1.7e308
    assert axis.limits[0][1] >= 1.7e308


@pytest.mark.parametrize("dimensions", [2, 3])
def test_render_flight_preview_writes_png_with_requested_dimensions(
    tmp_path, dimensions
):
    trajectory = tmp_path / "trajectory.csv"
    output = tmp_path / "nested" / "preview.png"
    write_trajectory(trajectory, dimensions)

    result = render_flight_preview(
        trajectory, output, step=0, width=320, height=200
    )

    assert result == output
    assert output.stat().st_size > 100
    assert png_dimensions(output) == (320, 200)


def test_render_flight_preview_accepts_numpy_integer_options(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    output = tmp_path / "preview.png"
    write_trajectory(trajectory)

    render_flight_preview(
        trajectory,
        output,
        step=np.int64(0),
        width=np.int64(240),
        height=np.int64(160),
        dpi=np.int64(80),
    )

    assert png_dimensions(output) == (240, 160)


def test_render_flight_preview_rejects_non_png_suffix_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(
        cg_preview,
        "load_trajectory",
        lambda *_args, **_kwargs: pytest.fail("trajectory loaded before suffix validation"),
    )

    with pytest.raises(ValueError, match="preview output path must use a .png suffix"):
        render_flight_preview(tmp_path / "trajectory.csv", tmp_path / "preview.jpg", step=0)


def test_render_flight_preview_scales_extreme_finite_coordinates(tmp_path):
    trajectory = tmp_path / "extreme.csv"
    output = tmp_path / "extreme-preview.png"
    trajectory.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,-1.7e308,-1.7e308,1,0\n"
        "0,0.0,1,fly,1.7e308,1.7e308,1,0\n",
        encoding="utf-8",
    )

    render_flight_preview(trajectory, output, step=0, width=160, height=120)

    assert png_dimensions(output) == (160, 120)


def test_render_flight_preview_overlays_matching_predator_sample(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    predator = tmp_path / "predator.csv"
    output = tmp_path / "preview.png"
    write_trajectory(trajectory)
    write_predator(predator)

    render_flight_preview(
        trajectory, output, step=0, predator_path=predator, width=240, height=160
    )

    assert png_dimensions(output) == (240, 160)


def test_predator_preview_header_trims_column_name_whitespace(tmp_path):
    predator = tmp_path / "predator-spaced-header.csv"
    predator.write_text(
        " step , time , x , y , z \n0,0.0,3,3,3\n",
        encoding="utf-8",
    )

    position = cg_preview._predator_position(predator, step=0, dimensions=3)

    assert position.tolist() == [3.0, 3.0, 3.0]


def test_predator_preview_rejects_duplicate_columns_after_trimming(tmp_path):
    predator = tmp_path / "predator-duplicate-header.csv"
    predator.write_text(
        "step,time,x, x ,y,z\n0,0.0,3,4,3,3\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="predator trajectory header contains duplicate columns",
    ):
        cg_preview._predator_position(predator, step=0, dimensions=3)


def test_render_flight_preview_rejects_missing_predator_step(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    predator = tmp_path / "predator.csv"
    output = tmp_path / "preview.png"
    write_trajectory(trajectory)
    write_predator(predator)

    with pytest.raises(ValueError, match="predator trajectory has no sample at step 1"):
        render_flight_preview(trajectory, output, step=1, predator_path=predator)

    assert not output.exists()


def test_render_flight_preview_rejects_predator_time_mismatch(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    predator = tmp_path / "predator.csv"
    output = tmp_path / "preview.png"
    write_trajectory(trajectory)
    predator.write_text(
        "step,time,x,y,z,v_x,v_y,v_z\n"
        "0,0.25,3,3,3,0,0,0\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="predator trajectory step 0 has time 0.25; swarm trajectory time is 0.0",
    ):
        render_flight_preview(trajectory, output, step=0, predator_path=predator)

    assert not output.exists()


def test_render_flight_preview_rejects_dimension_mismatch(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    predator = tmp_path / "predator.csv"
    write_trajectory(trajectory, dimensions=3)
    write_predator(predator, dimensions=2)

    with pytest.raises(ValueError, match="dimensions must match"):
        render_flight_preview(
            trajectory, tmp_path / "preview.png", step=0, predator_path=predator
        )


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            "step,time,x,y,z,v_x,v_y,v_z\n0,0,3,3,3,0,0,0\n1,1,nan,3,3,0,0,0\n",
            "step 1 position must be finite",
        ),
        (
            "step,time,x,y,z,v_x,v_y,v_z\n0,0,3,3,3,0,0,0\n1,1,3,3\n",
            "row 3 has a different number of values",
        ),
        (
            "step,time,x,y,z,v_x,v_y,v_z\n0,0,3,3,3,0,0,0\n1,1,3,3,3,0,0,0\n1,2,4,4,4,0,0,0\n",
            "duplicates step 1",
        ),
    ],
)
def test_preview_rejects_invalid_predator_rows_even_outside_requested_step(
    tmp_path, rows, message
):
    trajectory = tmp_path / "trajectory.csv"
    predator = tmp_path / "predator.csv"
    write_trajectory(trajectory)
    predator.write_text(rows, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        render_flight_preview(
            trajectory, tmp_path / "preview.png", step=0, predator_path=predator
        )


def test_preview_rejects_invalid_utf8_in_predator_rows(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    predator = tmp_path / "predator.csv"
    write_trajectory(trajectory)
    predator.write_bytes(
        b"step,time,x,y,z,v_x,v_y,v_z\n0,0,3,3,3,0,0,0\n1,1,\xff,3,3,0,0,0\n"
    )

    with pytest.raises(ValueError, match="predator trajectory .* is not valid UTF-8"):
        render_flight_preview(
            trajectory, tmp_path / "preview.png", step=0, predator_path=predator
        )


def test_render_flight_preview_rejects_missing_step(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    write_trajectory(trajectory)

    with pytest.raises(ValueError, match="trajectory has no sample at step 9"):
        render_flight_preview(trajectory, tmp_path / "preview.png", step=9)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"width": 0}, "width must be a positive integer"),
        ({"height": -1}, "height must be a positive integer"),
        ({"dpi": 1.5}, "dpi must be a positive integer"),
        ({"width": True}, "width must be a positive integer"),
    ],
)
def test_render_flight_preview_rejects_invalid_dimensions(tmp_path, kwargs, message):
    trajectory = tmp_path / "trajectory.csv"
    write_trajectory(trajectory)

    with pytest.raises(ValueError, match=message):
        render_flight_preview(
            trajectory, tmp_path / "preview.png", step=0, **kwargs
        )


@pytest.mark.parametrize("overwrite_predator", [False, True])
def test_render_flight_preview_never_overwrites_input_csv(
    tmp_path, overwrite_predator
):
    trajectory = tmp_path / "trajectory.csv"
    predator = tmp_path / "predator.csv"
    write_trajectory(trajectory)
    write_predator(predator)
    output = predator if overwrite_predator else trajectory
    original = output.read_bytes()

    with pytest.raises(ValueError, match="must not overwrite an input trajectory"):
        render_flight_preview(
            trajectory,
            output,
            step=0,
            predator_path=predator if overwrite_predator else None,
        )

    assert output.read_bytes() == original


def test_render_failure_preserves_existing_preview_and_cleans_temporary_file(
    tmp_path, monkeypatch
):
    trajectory = tmp_path / "trajectory.csv"
    output = tmp_path / "preview.png"
    write_trajectory(trajectory)
    output.write_bytes(b"previous preview")

    def fail_savefig(*_args, **_kwargs):
        raise OSError("simulated image write failure")

    monkeypatch.setattr(cg_preview.Figure, "savefig", fail_savefig)

    with pytest.raises(OSError, match="simulated image write failure"):
        render_flight_preview(trajectory, output, step=0)

    assert output.read_bytes() == b"previous preview"
    assert list(tmp_path.glob(".preview.*.png")) == []


def test_preview_cli_reports_output_path_errors_without_traceback(
    tmp_path, monkeypatch, capsys
):
    trajectory = tmp_path / "trajectory.csv"
    blocked_parent = tmp_path / "not-a-directory"
    write_trajectory(trajectory)
    blocked_parent.write_text("file blocks directory creation", encoding="utf-8")
    monkeypatch.setattr(
        preview_module,
        "parse_args",
        lambda: Namespace(
            trajectory=trajectory,
            step=0,
            output=blocked_parent / "preview.png",
            predator_trajectory=None,
            width=240,
            height=160,
        ),
    )

    with pytest.raises(SystemExit) as error:
        preview_module.main()

    assert "not-a-directory" in str(error.value)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("predator_enabled", [False, True])
def test_flight_experiment_output_renders_directly_to_software_preview(
    tmp_path, monkeypatch, predator_enabled
):
    config = tmp_path / "flight.json"
    config.write_text(
        f'{{"n": 4, "dimensions": 3, "predator_enabled": {str(predator_enabled).lower()}}}',
        encoding="utf-8",
    )
    output = tmp_path / "results"
    monkeypatch.setattr(
        flight_module,
        "parse_args",
        lambda: Namespace(
            config=config,
            steps=3,
            seed=5,
            n=None,
            snapshot_every=2,
            output=output,
        ),
    )

    flight_module.main()

    run_dir = output / "flight" / "seed5"
    predator_path = run_dir / "predator.csv"
    assert predator_path.exists() is predator_enabled
    with (run_dir / "trajectory.csv").open(newline="", encoding="utf-8") as handle:
        trajectory_rows = list(csv.DictReader(handle))
    assert sorted({int(row["step"]) for row in trajectory_rows}) == [0, 2, 3]
    assert len(trajectory_rows) == 12
    if predator_enabled:
        with predator_path.open(newline="", encoding="utf-8") as handle:
            predator_rows = list(csv.DictReader(handle))
        assert [int(row["step"]) for row in predator_rows] == [0, 1, 2, 3]
    preview = render_flight_preview(
        run_dir / "trajectory.csv",
        tmp_path / "preview.png",
        step=3,
        predator_path=predator_path if predator_enabled else None,
        width=240,
        height=160,
    )
    assert png_dimensions(preview) == (240, 160)
