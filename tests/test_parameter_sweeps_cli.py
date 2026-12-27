import importlib.util
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_parameter_sweeps.py"
spec = importlib.util.spec_from_file_location("run_parameter_sweeps_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_parameter_sweep_follower_waypoint_distance_handles_wrap_seam():
    params = module.FlightParams(
        n=3,
        dimensions=2,
        world_size=(10.0, 10.0),
        boundary="wrap",
    )

    distance = module.mean_follower_waypoint_distance(
        np.asarray([[0.0, 0.0], [0.5, 0.0], [9.5, 0.0]]),
        np.asarray([True, False, False]),
        np.asarray([0.0, 0.0]),
        params,
    )

    assert distance == pytest.approx(0.0)


@pytest.mark.parametrize(
    "seeds",
    ["", "0,,2", "0,not-an-int", "0,-2", "+1", "1_0", "0x10"],
)
def test_parameter_sweeps_rejects_invalid_seed_lists_before_loading_config(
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


@pytest.mark.parametrize("seeds", ["0,0", "1, 2,1"])
def test_parameter_sweeps_rejects_duplicate_seeds_before_loading_config(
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

    with pytest.raises(SystemExit, match="seeds must not contain duplicates"):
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
def test_parameter_sweeps_rejects_invalid_run_sizes_before_loading_config(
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


def test_parameter_sweep_tail_summaries_match_metric_step_window(monkeypatch):
    class StepSimulation:
        def __init__(self, params, seed):
            self.params = params
            self.seed = seed
            self.step_index = 0
            self.positions = [0.0, 0.0]
            self.leader_mask = np.asarray([True, False])

        def metrics(self):
            value = float(self.step_index)
            return {
                "polarization": value,
                "mean_speed": value,
                "mean_nearest_distance": value,
                "leader_distance_mean": value,
                "leader_reach_fraction": value,
                "follower_leader_velocity_alignment": value,
                "follower_waypoint_velocity_alignment": value,
                "predator_distance_mean": value,
                "predator_distance_min": value,
                "within_avoidance_fraction": value,
            }

        def step(self):
            self.step_index += 1
            self.positions = [float(self.step_index)] * 2

        def _leader_waypoint(self):
            return np.zeros(2)

    monkeypatch.setattr(module, "FlightSimulation", StepSimulation)
    monkeypatch.setattr(
        module,
        "mean_spatial_spread",
        lambda positions, _params: positions[0],
    )
    monkeypatch.setattr(
        module,
        "mean_follower_waypoint_distance",
        lambda positions, _leader_mask, _waypoint, _params: positions[0],
    )

    summary = module.run_sim(params=object(), seed=0, steps=4)

    assert summary["mean_speed_tail"] == pytest.approx(3.0)
    assert summary["spread_tail"] == pytest.approx(3.0)
    assert summary["follower_centroid_to_waypoint_tail"] == pytest.approx(3.0)
    assert summary["mean_speed_tail_valid_samples"] == 3.0
    assert summary["spread_tail_valid_samples"] == 3.0
    assert summary["follower_centroid_to_waypoint_tail_valid_samples"] == 3.0
