import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_species_ablation.py"
spec = importlib.util.spec_from_file_location("run_species_ablation_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_species_ablation_mean_speed_avoids_individual_norm_overflow():
    velocities = np.asarray([[1.7e308, 1.7e308], [0.0, 0.0]])

    mean_speed = module._mean_speed(velocities)

    assert mean_speed == pytest.approx(np.sqrt(2.0) * 0.5 * 1.7e308)


@pytest.mark.parametrize(
    ("seeds", "message"),
    [
        ("", "comma-separated list of non-negative integers"),
        ("0,,2", "comma-separated list of non-negative integers"),
        ("0,not-an-int", "comma-separated list of non-negative integers"),
        ("+1", "comma-separated list of non-negative integers"),
        ("1_0", "comma-separated list of non-negative integers"),
        (" 0x10 ", "comma-separated list of non-negative integers"),
        ("0,-2", "comma-separated list of non-negative integers"),
        ("1,1", "must not contain duplicates"),
        ("0,2,0", "must not contain duplicates"),
    ],
)
def test_species_ablation_rejects_invalid_seeds_before_loading_config(
    monkeypatch, seeds, message
):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds=seeds,
            steps=10,
            config=Path("missing.json"),
            n=None,
            output=Path("unused"),
        ),
    )

    with pytest.raises(SystemExit, match=message):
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
def test_species_ablation_rejects_invalid_run_sizes_before_loading_config(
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


def test_species_ablation_tail_means_ignore_nonfinite_samples(monkeypatch):
    class StepSimulation:
        def __init__(self, params, seed):
            self.params = params
            self.seed = seed
            self.step_index = 0
            self.agent_species = ["fly", "mosquito"]
            self.velocities = np.asarray([[1.0, 0.0], [0.0, 1.0]])

        def metrics(self):
            values_by_step = {
                0: (0.0, 0.0, 0.0, 0.0),
                1: (float("nan"), 2.0, float("nan"), 1.0),
                2: (4.0, 4.0, 7.0, float("nan")),
            }
            polarization, speed, nearest, neighbors = values_by_step[self.step_index]
            return {
                "polarization": polarization,
                "mean_speed": speed,
                "mean_nearest_distance": nearest,
                "mean_neighbors": neighbors,
                "inside_fraction": 1.0,
            }

        def step(self):
            self.step_index += 1

    monkeypatch.setattr(module, "FlightSimulation", StepSimulation)

    summary = module.run_condition(params=object(), seed=0, steps=2)

    assert summary["polarization_tail_mean"] == pytest.approx(4.0)
    assert summary["mean_speed_tail_mean"] == pytest.approx(3.0)
    assert summary["mean_nearest_tail_mean"] == pytest.approx(7.0)
    assert summary["mean_neighbors_tail_mean"] == pytest.approx(1.0)
    assert summary["polarization_tail_valid_samples"] == 1.0
    assert summary["mean_speed_tail_valid_samples"] == 2.0
    assert summary["mean_nearest_distance_tail_valid_samples"] == 1.0
    assert summary["mean_neighbors_tail_valid_samples"] == 1.0


def test_species_ablation_mixed_condition_uses_configured_mosquito_fraction(
    tmp_path, monkeypatch
):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"n": 4, "species_mode": "mixed", "mosquito_fraction": 0.2}),
        encoding="utf-8",
    )
    output = tmp_path / "results"
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds="0",
            steps=1,
            config=config,
            n=None,
            output=output,
        ),
    )
    observed_params = []
    monkeypatch.setattr(
        module,
        "run_condition",
        lambda params, seed, steps: (
            observed_params.append(params) or {"seed_seen": float(seed + steps)}
        ),
    )

    module.main()

    assert [params.mosquito_fraction for params in observed_params] == [
        0.0,
        1.0,
        0.2,
    ]
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["conditions"]["mixed"] == pytest.approx(0.2)


def test_species_ablation_atomic_write_preserves_existing_file_on_replace_failure(
    tmp_path, monkeypatch
):
    destination = tmp_path / "summary.csv"
    destination.write_text("previous result\n", encoding="utf-8")

    def fail_replace(_source, _destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(module.os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated replace failure"):
        module._atomic_write(destination, lambda handle: handle.write("new result\n"))

    assert destination.read_text(encoding="utf-8") == "previous result\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["summary.csv"]


def test_species_ablation_does_not_touch_output_if_simulation_fails(
    tmp_path, monkeypatch
):
    output = tmp_path / "results"
    output.mkdir()
    metadata = output / "metadata.json"
    summary = output / "summary.csv"
    metadata.write_text("old metadata\n", encoding="utf-8")
    summary.write_text("old summary\n", encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds="0",
            steps=1,
            config=config,
            n=None,
            output=output,
        ),
    )

    def fail_simulation(*_args, **_kwargs):
        raise RuntimeError("simulated simulation failure")

    monkeypatch.setattr(module, "run_condition", fail_simulation)

    with pytest.raises(RuntimeError, match="simulated simulation failure"):
        module.main()

    assert metadata.read_text(encoding="utf-8") == "old metadata\n"
    assert summary.read_text(encoding="utf-8") == "old summary\n"
    assert sorted(path.name for path in output.iterdir()) == [
        "metadata.json",
        "summary.csv",
    ]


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
            n=2, dimensions=2, world_size=(20.0, 20.0)
        ),
    )
    monkeypatch.setattr(
        module,
        "run_condition",
        lambda _params, seed, steps: {"mean_speed": float(seed + steps + 1)},
    )


def test_species_ablation_success_publishes_outputs_without_marker(tmp_path, monkeypatch):
    output = tmp_path / "ablation"
    _configure_output_run(monkeypatch, output)

    module.main()

    assert (output / "metadata.json").is_file()
    assert (output / "summary.csv").is_file()
    assert not (output / ".species-ablation-output-incomplete").exists()


@pytest.mark.parametrize("failed_name", ["metadata.json", "summary.csv"])
def test_species_ablation_publication_failure_marks_outputs_incomplete(
    tmp_path, monkeypatch, failed_name
):
    output = tmp_path / "ablation"
    _configure_output_run(monkeypatch, output)
    original_replace = module.os.replace

    def fail_selected_replace(source, destination):
        if Path(destination).name == failed_name:
            raise OSError("simulated species publication failure")
        return original_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_selected_replace)
    with pytest.raises(OSError, match="simulated species publication failure"):
        module.main()

    marker = output / ".species-ablation-output-incomplete"
    assert marker.is_file()
    assert "Inspect or restore" in marker.read_text(encoding="utf-8")
    assert not any(path.name.endswith(".tmp") for path in output.iterdir())

    monkeypatch.setattr(
        module,
        "run_condition",
        lambda *_args, **_kwargs: pytest.fail("marked output must block simulation"),
    )
    with pytest.raises(
        RuntimeError,
        match="incomplete species-ablation output publication detected",
    ):
        module.main()
