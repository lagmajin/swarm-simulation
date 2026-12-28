import importlib.util
from argparse import Namespace
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_predator_ablation.py"
spec = importlib.util.spec_from_file_location("run_predator_ablation_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_predator_ablation_atomic_write_preserves_existing_file_on_replace_failure(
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


@pytest.mark.parametrize(
    "seeds",
    ["", "0,,2", "0,not-an-int", "0,-2", "+1", "1_0", "0x10"],
)
def test_predator_ablation_rejects_invalid_seed_lists_before_loading_config(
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


@pytest.mark.parametrize("seeds", ["0,0", "1,2,1"])
def test_predator_ablation_rejects_duplicate_seeds_before_loading_config(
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
def test_predator_ablation_rejects_invalid_run_sizes_before_loading_config(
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


def test_predator_ablation_spread_tail_matches_metric_tail(monkeypatch):
    class StepSimulation:
        def __init__(self, params, seed):
            self.params = params
            self.seed = seed
            self.step_index = 0
            self.positions = [0.0]

        def metrics(self):
            value = float(self.step_index)
            return {
                "polarization": value,
                "mean_speed": float("nan") if self.step_index == 2 else value,
                "mean_nearest_distance": value,
                "mean_neighbors": value,
                "inside_fraction": value,
                "predator_distance_mean": value,
                "predator_distance_min": value,
                "within_avoidance_fraction": value,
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

    assert summary["mean_speed_tail_mean"] == pytest.approx(3.5)
    assert summary["spread_tail_mean"] == pytest.approx(3.0)
    assert summary["mean_speed_tail_valid_samples"] == 2.0
    assert summary["spread_tail_valid_samples"] == 3.0
