import importlib.util
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_leader_velocity_ablation.py"
)
spec = importlib.util.spec_from_file_location("run_leader_velocity_ablation_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    "seeds",
    ["", "0,,2", "0,not-an-int", "0,-2", "+1", "1_0", "0x10"],
)
def test_leader_velocity_ablation_rejects_invalid_seed_lists_before_loading_config(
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


@pytest.mark.parametrize("seeds", ["1,1", "1,01", "0,2,0"])
def test_leader_velocity_ablation_rejects_duplicate_seeds_before_loading_config(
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

    with pytest.raises(SystemExit, match="--seeds must not contain duplicates"):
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
def test_leader_velocity_ablation_rejects_invalid_run_sizes_before_loading_config(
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


def test_leader_velocity_ablation_spread_tail_matches_metric_tail(monkeypatch):
    class StepSimulation:
        def __init__(self, params, seed):
            self.params = params
            self.seed = seed
            self.step_index = 0
            self.positions = [0.0]
            self.leader_mask = np.asarray([True, False])

        def metrics(self):
            value = float(self.step_index)
            return {
                "follower_leader_velocity_alignment": value,
                "follower_waypoint_velocity_alignment": value,
                "leader_reach_fraction": value,
                "polarization": value,
                "mean_speed": value,
                "mean_nearest_distance": value,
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
    assert summary["mean_speed_tail_valid_samples"] == 3.0
    assert summary["spread_tail_valid_samples"] == 3.0


@pytest.mark.parametrize("leader_mask", [[False, False], [True, True]])
def test_leader_velocity_ablation_run_requires_both_roles(monkeypatch, leader_mask):
    monkeypatch.setattr(
        module,
        "FlightSimulation",
        lambda *_args, **_kwargs: type(
            "RoleSimulation",
            (),
            {"leader_mask": np.asarray(leader_mask)},
        )(),
    )

    with pytest.raises(ValueError, match="at least one leader and one follower"):
        module.run_condition(params=object(), seed=3, steps=1)


def _configure_output_run(monkeypatch, output: Path) -> None:
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds="0",
            steps=1,
            config=output.parent / "unused-config.json",
            n=None,
            output=output,
        ),
    )
    monkeypatch.setattr(
        module,
        "load_experiment_params",
        lambda *_args: module.FlightParams(
            n=2,
            dimensions=2,
            world_size=(20.0, 20.0),
            leader_enabled=True,
        ),
    )
    monkeypatch.setattr(
        module,
        "run_condition",
        lambda _params, seed, steps: {"mean_speed_tail": float(seed + steps + 1)},
    )


def test_leader_velocity_ablation_rejects_config_without_leaders(
    tmp_path, monkeypatch
):
    output = tmp_path / "ablation"
    _configure_output_run(monkeypatch, output)
    monkeypatch.setattr(
        module,
        "load_experiment_params",
        lambda *_args: module.FlightParams(
            n=2, dimensions=2, world_size=(20.0, 20.0), leader_enabled=False
        ),
    )

    with pytest.raises(SystemExit, match="must enable leaders"):
        module.main()

    assert not output.exists()


def test_leader_velocity_ablation_success_publishes_outputs_without_marker(
    tmp_path, monkeypatch
):
    output = tmp_path / "ablation"
    _configure_output_run(monkeypatch, output)

    module.main()

    assert (output / "metadata.json").is_file()
    assert (output / "summary.csv").is_file()
    assert not (output / ".leader-velocity-output-incomplete").exists()


@pytest.mark.parametrize("failed_name", ["metadata.json", "summary.csv"])
def test_leader_velocity_publication_failure_marks_outputs_incomplete(
    tmp_path, monkeypatch, failed_name
):
    output = tmp_path / "ablation"
    _configure_output_run(monkeypatch, output)
    original_replace = module.os.replace

    def fail_selected_replace(source, destination):
        if Path(destination).name == failed_name:
            raise OSError("simulated leader-velocity publication failure")
        return original_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_selected_replace)

    with pytest.raises(
        OSError, match="simulated leader-velocity publication failure"
    ):
        module.main()

    marker = output / ".leader-velocity-output-incomplete"
    assert marker.is_file()
    assert "Inspect or restore" in marker.read_text(encoding="utf-8")
    assert not any(
        path.name.startswith((".metadata.", ".summary."))
        for path in output.iterdir()
    )
    monkeypatch.setattr(
        module,
        "run_condition",
        lambda *_args: pytest.fail("must reject marked output before simulation"),
    )
    with pytest.raises(
        RuntimeError,
        match="incomplete leader-velocity output publication detected",
    ):
        module.main()
