import importlib.util
import math
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from swarm_sim.calibration import load_trajectory

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_downsample_check.py"
spec = importlib.util.spec_from_file_location("run_downsample_check", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def write_trajectory(path):
    rows = ["step,time,agent_id,species,x,y,z,v_x,v_y,v_z"]
    samples = [
        (0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
        (1, 0.01, 0.01, 0.0, 1.0, 0.0, 0.0),
        (2, 0.02, 0.01, 0.01, 0.0, 1.0, 0.0),
        (3, 0.03, 0.01, 0.02, 0.0, 1.0, 0.0),
    ]
    for step, time, x, y, vx, vy, vz in samples:
        rows.append(f"{step},{time},0,fly,{x},{y},0,{vx},{vy},{vz}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_downsample_check_speed_stable_turn_shrinks(tmp_path):
    trajectory = tmp_path / "trajectory.csv"
    write_trajectory(trajectory)
    data = load_trajectory(trajectory)
    speed_1, turn_median_1, turn_p95_1 = module.summarise(data, 1)
    speed_2, turn_median_2, turn_p95_2 = module.summarise(data, 2)
    # Speed median is unchanged by subsampling.
    assert speed_1 == speed_2
    # Turn statistics shrink with stride (the 90 degree turn is divided
    # by the larger subsampled time span).
    assert turn_p95_1 > turn_p95_2
    assert turn_p95_1 > 0.0


def test_nominal_frequency_avoids_overflowing_dt_stride_product():
    frequency = module.nominal_frequency(1e308, 2)

    assert frequency > 0.0
    assert frequency == pytest.approx(5e-309, rel=1e-12, abs=0.0)


def test_nominal_frequency_is_unknown_without_observed_interval():
    assert math.isnan(module.nominal_frequency(None, 1))


@pytest.mark.parametrize("stride", [0, -1, True, 1.5])
def test_nominal_frequency_rejects_invalid_stride(stride):
    with pytest.raises(ValueError, match="stride must be a positive integer"):
        module.nominal_frequency(None, stride)


@pytest.mark.parametrize("dt", [0.0, -0.1, float("nan"), float("inf"), True])
def test_nominal_frequency_rejects_invalid_interval(dt):
    with pytest.raises(ValueError, match="dt must be a finite positive number"):
        module.nominal_frequency(dt, 1)


def test_downsample_check_uses_elapsed_time_not_global_median_dt(tmp_path):
    path = tmp_path / "irregular.csv"
    rows = [
        "step,time,agent_id,species,x,y,z,v_x,v_y,v_z",
        "0,0.0,0,fly,0,0,0,1,0,0",
        "1,0.1,1,fly,5,5,0,1,0,0",
        "2,0.3,0,fly,1,1,0,0,1,0",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _speed, turn_median, _turn_p95 = module.summarise(load_trajectory(path), 1)
    assert turn_median == pytest.approx((math.pi / 2) / 0.3)


def test_downsample_summary_indexes_sparse_agent_steps_in_one_pass():
    class SparseData:
        def __init__(self):
            self.step_reads = 0
            self.frames = {
                0: {0: (np.zeros(2), np.asarray([1.0, 0.0]))},
                1: {1: (np.zeros(2), np.asarray([0.0, 1.0]))},
                2: {
                    0: (np.zeros(2), np.asarray([0.0, 1.0])),
                    1: (np.zeros(2), np.asarray([1.0, 0.0])),
                },
            }
            self.times = {0: 0.0, 1: 1.0, 2: 2.0}
            self.species_by_agent = {0: "fly", 1: "fly"}

        @property
        def steps(self):
            self.step_reads += 1
            return [0, 1, 2]

    data = SparseData()

    speed_median, turn_median, _turn_p95 = module.summarise(data, stride=1)

    assert data.step_reads == 1
    assert speed_median == pytest.approx(1.0)
    assert turn_median == pytest.approx(3.0 * math.pi / 8.0)


def test_downsample_statistics_handle_large_finite_velocities(tmp_path):
    trajectory = tmp_path / "large_velocity.csv"
    trajectory.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,0,0,1e308,0\n"
        "1,1.0,0,fly,1,0,0,1e308\n",
        encoding="utf-8",
    )

    speed_median, turn_median, turn_p95 = module.summarise(
        load_trajectory(trajectory), 1
    )

    assert speed_median == pytest.approx(1e308)
    assert turn_median == pytest.approx(math.pi / 2)
    assert turn_p95 == pytest.approx(math.pi / 2)


def test_downsample_turn_rate_preserves_headings_when_norm_overflows(tmp_path):
    trajectory = tmp_path / "overflowing_norm.csv"
    trajectory.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,0,0,1.7e308,1.7e308\n"
        "1,1.0,0,fly,0,0,1.7e308,0\n",
        encoding="utf-8",
    )

    _speed_median, turn_median, turn_p95 = module.summarise(
        load_trajectory(trajectory), 1
    )

    assert turn_median == pytest.approx(math.pi / 4)
    assert turn_p95 == pytest.approx(math.pi / 4)


@pytest.mark.parametrize("stride", [0, -1, 1.5, True])
def test_downsample_check_rejects_invalid_stride(tmp_path, stride):
    trajectory = tmp_path / "trajectory.csv"
    write_trajectory(trajectory)
    with pytest.raises(ValueError, match="stride must be a positive integer"):
        module.summarise(load_trajectory(trajectory), stride)


@pytest.mark.parametrize(
    "strides",
    ["", "1,,2", ",1", "1,", "1,abc", "+1", "1_0", "0x1", "１"],
)
def test_downsample_cli_rejects_empty_or_invalid_list_before_loading(
    monkeypatch, strides
):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(strides=strides, trajectory=Path("does-not-exist.csv")),
    )
    with pytest.raises(SystemExit, match="stride"):
        module.main()


@pytest.mark.parametrize("strides", ["1,1", "2,1,2"])
def test_downsample_cli_rejects_duplicate_strides_before_loading(
    monkeypatch, strides
):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(strides=strides, trajectory=Path("does-not-exist.csv")),
    )

    with pytest.raises(SystemExit, match="--strides must not contain duplicates"):
        module.main()


def test_downsample_cli_reports_frequency_from_trajectory_dt(tmp_path, monkeypatch, capsys):
    trajectory = tmp_path / "slow_sampling.csv"
    trajectory.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,0,0,1,0\n"
        "1,0.1,0,fly,0.1,0,1,0\n"
        "2,0.2,0,fly,0.2,0,1,0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(strides="1,2", trajectory=trajectory),
    )

    module.main()

    output = capsys.readouterr().out
    assert "stride=1 (10 Hz nominal)" in output
    assert "stride=2 (5 Hz nominal)" in output


def test_downsample_cli_labels_single_frame_frequency_as_unknown(
    tmp_path, monkeypatch, capsys
):
    trajectory = tmp_path / "single_frame.csv"
    trajectory.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,0,0,1,0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(strides="1", trajectory=trajectory),
    )

    module.main()

    assert "stride=1 (sampling frequency unknown)" in capsys.readouterr().out


def test_downsample_cli_preserves_sub_hertz_frequency_precision(
    tmp_path, monkeypatch, capsys
):
    trajectory = tmp_path / "slow_sampling.csv"
    trajectory.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,0,0,1,0\n"
        "1,10.0,0,fly,10,0,1,0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(strides="1", trajectory=trajectory),
    )

    module.main()

    assert "stride=1 (0.1 Hz nominal)" in capsys.readouterr().out
