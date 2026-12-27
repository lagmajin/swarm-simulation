import importlib.util
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "run_waypoint_speed_sweep.py"
)
spec = importlib.util.spec_from_file_location("run_waypoint_speed_sweep_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_waypoint_sweep_measures_shortest_wrapped_leader_error():
    params = module.FlightParams(
        n=1,
        dimensions=2,
        world_size=(10.0, 10.0),
        boundary="wrap",
    )

    error = module.mean_leader_waypoint_error(
        np.asarray([[0.5, 5.0]]),
        np.asarray([True]),
        np.asarray([9.5, 5.0]),
        params,
    )

    assert error == pytest.approx(1.0)


@pytest.mark.parametrize(
    "seeds",
    ["", "0,,2", "0,not-an-int", "0,-2", "+1", "1_0", "0x10"],
)
def test_waypoint_sweep_rejects_invalid_seed_lists_before_loading_config(
    monkeypatch, seeds
):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds=seeds,
            steps=1,
            config=Path("missing.json"),
            n=None,
            output=Path("unused"),
        ),
    )

    with pytest.raises(
        SystemExit, match="comma-separated list of non-negative integers"
    ):
        module.main()


@pytest.mark.parametrize(
    ("steps", "n", "message"),
    [
        (0, None, "--steps must be positive"),
        (-1, None, "--steps must be positive"),
        (1, 0, "--n must be positive"),
        (1, -2, "--n must be positive"),
    ],
)
def test_waypoint_sweep_rejects_invalid_run_sizes_before_loading_config(
    monkeypatch, steps, n, message
):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds="0",
            steps=steps,
            config=Path("missing.json"),
            n=n,
            output=Path("unused"),
        ),
    )

    with pytest.raises(SystemExit, match=message):
        module.main()


def test_waypoint_sweep_spread_tail_matches_metric_tail(monkeypatch):
    class NoLeaderMask:
        def any(self):
            return False

    class StepSimulation:
        def __init__(self, params, seed):
            self.params = params
            self.seed = seed
            self.step_index = 0
            self.positions = [0.0]
            self.leader_mask = NoLeaderMask()

        def metrics(self):
            value = float(self.step_index)
            return {
                "follower_waypoint_velocity_alignment": value,
                "follower_leader_velocity_alignment": value,
                "polarization": float("nan") if self.step_index == 2 else value,
                "leader_reach_fraction": value,
                "mean_speed": value,
            }

        def step(self):
            self.step_index += 1
            self.positions = [float(self.step_index)]

    monkeypatch.setattr(module, "FlightSimulation", StepSimulation)
    monkeypatch.setattr(
        module,
        "mean_spatial_spread",
        lambda positions, _params: positions[0],
    )

    summary = module.run_condition(params=object(), seed=0, steps=4)

    assert summary["mean_speed_tail"] == pytest.approx(3.0)
    assert summary["spread_tail"] == pytest.approx(3.0)
    assert summary["polarization_tail"] == pytest.approx(3.5)
    assert summary["polarization_tail_valid_samples"] == 2.0
    assert summary["mean_speed_tail_valid_samples"] == 3.0
    assert summary["spread_tail_valid_samples"] == 3.0
    assert summary["leader_waypoint_error_tail_valid_samples"] == 0.0
