import importlib.util
from argparse import Namespace
import json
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


def test_parameter_sweep_follower_waypoint_distance_avoids_mean_overflow():
    params = module.FlightParams(
        n=2,
        dimensions=2,
        world_size=(1e308, 1e308),
        boundary="reflect",
    )

    distance = module.mean_follower_waypoint_distance(
        np.asarray([[1e308, 1e308], [1e308, 1e308]]),
        np.asarray([False, False]),
        np.zeros(2),
        params,
    )

    assert distance == pytest.approx(np.sqrt(2.0) * 1e308)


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


def _parameter_sweep_args(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n": 2, "dimensions": 2}), encoding="utf-8")
    return Namespace(
        seeds="0",
        steps=1,
        config=config,
        n=None,
        output=tmp_path / "sweep-output",
    )


def test_parameter_sweep_publishes_complete_outputs_and_clears_marker(
    tmp_path, monkeypatch
):
    args = _parameter_sweep_args(tmp_path)
    monkeypatch.setattr(module, "parse_args", lambda: args)
    monkeypatch.setattr(module, "run_sim", lambda *_args, **_kwargs: {"result": 1.0})

    module.main()

    assert {
        path.name for path in args.output.iterdir()
    } == {"metadata.json", "leader_sweep.csv", "predator_sweep.csv"}
    metadata = json.loads(
        (args.output / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["seeds"] == [0]


def test_parameter_sweep_marks_failed_publication_and_blocks_rerun(
    tmp_path, monkeypatch
):
    args = _parameter_sweep_args(tmp_path)
    args.output.mkdir()
    previous = {
        "metadata.json": "old metadata\n",
        "leader_sweep.csv": "old leader\n",
        "predator_sweep.csv": "old predator\n",
    }
    for name, contents in previous.items():
        (args.output / name).write_text(contents, encoding="utf-8")
    monkeypatch.setattr(module, "parse_args", lambda: args)
    run_calls = []
    monkeypatch.setattr(
        module,
        "run_sim",
        lambda *_args, **_kwargs: run_calls.append(None) or {"result": 1.0},
    )
    original_replace = module.os.replace

    def fail_csv_replace(source, destination):
        if Path(destination).name == "metadata.json":
            raise OSError("simulated parameter-sweep publication failure")
        return original_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_csv_replace)
    with pytest.raises(OSError, match="simulated parameter-sweep publication failure"):
        module.main()

    marker = args.output / ".parameter-sweeps-output-incomplete"
    assert marker.is_file()
    assert {
        name: (args.output / name).read_text(encoding="utf-8")
        for name in previous
    } == previous
    calls_after_failure = len(run_calls)
    with pytest.raises(
        RuntimeError, match="incomplete parameter-sweep output publication detected"
    ):
        module.main()
    assert len(run_calls) == calls_after_failure
