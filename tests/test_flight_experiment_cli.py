import importlib.util
from argparse import Namespace
import csv
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_flight_experiment.py"
spec = importlib.util.spec_from_file_location("run_flight_experiment_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"steps": 0}, "--steps must be positive"),
        ({"steps": -1}, "--steps must be positive"),
        ({"snapshot_every": 0}, "--snapshot-every must be positive"),
        ({"seed": -1}, "--seed must be non-negative"),
        ({"n": 0}, "--n must be positive"),
        ({"n": -5}, "--n must be positive"),
    ],
)
def test_flight_experiment_rejects_invalid_run_args_before_loading_config(
    monkeypatch, overrides, message
):
    args = {
        "steps": 1,
        "snapshot_every": 1,
        "seed": 0,
        "n": None,
        "config": Path("missing.json"),
        "output": Path("unused"),
    }
    args.update(overrides)
    monkeypatch.setattr(module, "parse_args", lambda: Namespace(**args))

    with pytest.raises(SystemExit, match=message):
        module.main()


def _valid_run_args(config: Path, output: Path) -> Namespace:
    return Namespace(
        steps=1,
        snapshot_every=1,
        seed=0,
        n=None,
        config=config,
        output=output,
    )


def test_flight_experiment_missing_config_exits_cleanly(tmp_path, monkeypatch):
    missing = tmp_path / "does_not_exist.json"
    monkeypatch.setattr(
        module, "parse_args", lambda: _valid_run_args(missing, tmp_path / "out")
    )

    with pytest.raises(SystemExit, match="cannot read config"):
        module.main()


def test_flight_experiment_invalid_json_exits_cleanly(tmp_path, monkeypatch):
    config = tmp_path / "bad.json"
    config.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(
        module, "parse_args", lambda: _valid_run_args(config, tmp_path / "out")
    )

    with pytest.raises(SystemExit, match="invalid JSON"):
        module.main()


def test_flight_experiment_invalid_config_value_exits_cleanly(tmp_path, monkeypatch):
    config = tmp_path / "bad_value.json"
    config.write_text(json.dumps({"n": -5}), encoding="utf-8")
    monkeypatch.setattr(
        module, "parse_args", lambda: _valid_run_args(config, tmp_path / "out")
    )

    with pytest.raises(SystemExit, match="invalid flight config"):
        module.main()


def test_flight_experiment_unknown_config_key_exits_cleanly(tmp_path, monkeypatch):
    config = tmp_path / "unknown_key.json"
    config.write_text(json.dumps({"unexpected_param": 1}), encoding="utf-8")
    monkeypatch.setattr(
        module, "parse_args", lambda: _valid_run_args(config, tmp_path / "out")
    )

    with pytest.raises(SystemExit, match="invalid flight config"):
        module.main()


def test_flight_config_accepts_utf8_bom(tmp_path):
    config = tmp_path / "bom_config.json"
    config.write_text(json.dumps({"n": 4, "dimensions": 2}), encoding="utf-8-sig")

    params = module.load_params(config)

    assert params.n == 4
    assert params.dimensions == 2


@pytest.mark.parametrize(
    ("steps", "snapshot_every", "trajectory_steps"),
    [
        (3, 2, [0, 2, 3]),
        (3, 10, [0, 3]),
    ],
)
def test_flight_experiment_outputs_keep_step_schedules_aligned(
    tmp_path, monkeypatch, steps, snapshot_every, trajectory_steps
):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "n": 4,
                "dimensions": 2,
                "predator_enabled": True,
                "leader_enabled": True,
                "leader_fraction": 0.5,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "output"
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            steps=steps,
            snapshot_every=snapshot_every,
            seed=1,
            n=None,
            config=config,
            output=output,
        ),
    )

    module.main()

    run_dir = output / "config" / "seed1"
    with (run_dir / "trajectory.csv").open(encoding="utf-8", newline="") as handle:
        trajectory_rows = list(csv.DictReader(handle))
    with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as handle:
        metric_rows = list(csv.DictReader(handle))
    with (run_dir / "predator.csv").open(encoding="utf-8", newline="") as handle:
        predator_rows = list(csv.DictReader(handle))

    assert sorted({int(row["step"]) for row in trajectory_rows}) == trajectory_steps
    assert len(trajectory_rows) == 4 * len(trajectory_steps)
    assert [int(float(row["step"])) for row in metric_rows] == list(range(steps + 1))
    assert [int(row["step"]) for row in predator_rows] == list(range(steps + 1))


def test_disabled_predator_rerun_removes_stale_predator_output(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    output = tmp_path / "output"
    args = _valid_run_args(config, output)
    monkeypatch.setattr(module, "parse_args", lambda: args)

    config.write_text(
        json.dumps({"n": 2, "dimensions": 2, "predator_enabled": True}),
        encoding="utf-8",
    )
    module.main()
    run_dir = output / "config" / "seed0"
    predator = run_dir / "predator.csv"
    assert predator.exists()

    config.write_text(
        json.dumps({"n": 2, "dimensions": 2, "predator_enabled": False}),
        encoding="utf-8",
    )
    module.main()

    assert not predator.exists()
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["params"]["predator_enabled"] is False
    assert not (run_dir / ".flight-output-incomplete").exists()


def test_flight_metadata_write_failure_preserves_previous_file(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n": 2, "dimensions": 2}), encoding="utf-8")
    output = tmp_path / "output"
    run_dir = output / "config" / "seed0"
    run_dir.mkdir(parents=True)
    metadata = run_dir / "metadata.json"
    metadata.write_text("previous complete metadata\n", encoding="utf-8")
    monkeypatch.setattr(
        module, "parse_args", lambda: _valid_run_args(config, output)
    )

    original_write_text = Path.write_text

    def fail_temporary_metadata(path, data, *args, **kwargs):
        if path.name.startswith(".metadata.") and path.suffix == ".json":
            original_write_text(path, "{partial", *args, **kwargs)
            raise OSError("simulated metadata write failure")
        return original_write_text(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_temporary_metadata)

    with pytest.raises(OSError, match="simulated metadata write failure"):
        module.main()

    assert metadata.read_text(encoding="utf-8") == "previous complete metadata\n"
    assert sorted(path.name for path in run_dir.iterdir()) == ["metadata.json"]


def test_simulation_failure_preserves_previous_run_outputs(tmp_path, monkeypatch):
    config = tmp_path / "predator.json"
    config.write_text(
        json.dumps(
            {
                "n": 2,
                "dimensions": 2,
                "predator_enabled": True,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "output"
    run_dir = output / "predator" / "seed0"
    run_dir.mkdir(parents=True)
    previous_outputs = {
        "metadata.json": "previous metadata\n",
        "trajectory.csv": "previous trajectory\n",
        "metrics.csv": "previous metrics\n",
        "predator.csv": "previous predator\n",
    }
    for name, contents in previous_outputs.items():
        (run_dir / name).write_text(contents, encoding="utf-8")
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            steps=2,
            snapshot_every=1,
            seed=0,
            n=None,
            config=config,
            output=output,
        ),
    )

    class FailingSimulation(module.FlightSimulation):
        def step(self):
            raise RuntimeError("simulated step failure")

    monkeypatch.setattr(module, "FlightSimulation", FailingSimulation)

    with pytest.raises(RuntimeError, match="simulated step failure"):
        module.main()

    assert {
        name: (run_dir / name).read_text(encoding="utf-8")
        for name in previous_outputs
    } == previous_outputs
    assert sorted(path.name for path in run_dir.iterdir()) == sorted(previous_outputs)


@pytest.mark.parametrize(
    ("predator_enabled", "failed_name"),
    [
        (True, "trajectory.csv"),
        (True, "metrics.csv"),
        (True, "predator.csv"),
        (True, "metadata.json"),
        (False, "trajectory.csv"),
        (False, "metrics.csv"),
        (False, "metadata.json"),
    ],
)
def test_failed_output_publication_marks_run_incomplete(
    tmp_path, monkeypatch, predator_enabled, failed_name
):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"n": 2, "dimensions": 2, "predator_enabled": predator_enabled}),
        encoding="utf-8",
    )
    output = tmp_path / "output"
    run_dir = output / "config" / "seed0"
    run_dir.mkdir(parents=True)
    for name in ("trajectory.csv", "metrics.csv", "predator.csv", "metadata.json"):
        (run_dir / name).write_text("previous\n", encoding="utf-8")
    monkeypatch.setattr(module, "parse_args", lambda: _valid_run_args(config, output))
    original_replace = module.os.replace

    def fail_replace(source, destination):
        if Path(destination).name == failed_name:
            raise OSError("simulated publication failure")
        return original_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated publication failure"):
        module.main()

    marker = run_dir / ".flight-output-incomplete"
    assert marker.is_file()
    assert "Inspect or restore" in marker.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="incomplete flight output publication detected"):
        module.main()


def test_failed_stale_predator_removal_marks_run_incomplete(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"n": 2, "dimensions": 2, "predator_enabled": False}),
        encoding="utf-8",
    )
    output = tmp_path / "output"
    run_dir = output / "config" / "seed0"
    run_dir.mkdir(parents=True)
    predator = run_dir / "predator.csv"
    predator.write_text("previous predator\n", encoding="utf-8")
    monkeypatch.setattr(module, "parse_args", lambda: _valid_run_args(config, output))
    original_unlink = Path.unlink

    def fail_predator_unlink(path, *args, **kwargs):
        if path == predator:
            raise OSError("simulated removal failure")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_predator_unlink)
    with pytest.raises(OSError, match="simulated removal failure"):
        module.main()

    assert (run_dir / ".flight-output-incomplete").exists()
    assert predator.read_text(encoding="utf-8") == "previous predator\n"


def test_existing_incomplete_marker_blocks_before_simulation(
    tmp_path, monkeypatch
):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n": 2, "dimensions": 2}), encoding="utf-8")
    output = tmp_path / "output"
    run_dir = output / "config" / "seed0"
    run_dir.mkdir(parents=True)
    (run_dir / ".flight-output-incomplete").write_text("interrupted\n", encoding="utf-8")
    monkeypatch.setattr(module, "parse_args", lambda: _valid_run_args(config, output))

    def unexpected_simulation(*_args, **_kwargs):
        raise AssertionError("simulation must not start for an incomplete output")

    monkeypatch.setattr(module, "FlightSimulation", unexpected_simulation)

    with pytest.raises(RuntimeError, match="incomplete flight output publication detected"):
        module.main()


def test_second_run_is_rejected_while_first_run_publishes(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n": 2, "dimensions": 2}), encoding="utf-8")
    output = tmp_path / "output"
    monkeypatch.setattr(module, "parse_args", lambda: _valid_run_args(config, output))
    original_replace = module.os.replace
    competing_run_rejected = False

    def attempt_competing_run_during_publication(source, destination):
        nonlocal competing_run_rejected
        if not competing_run_rejected:
            competing_run_rejected = True
            with pytest.raises(
                RuntimeError,
                match="incomplete flight output publication detected",
            ):
                module.main()
        return original_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", attempt_competing_run_during_publication)

    module.main()

    run_dir = output / "config" / "seed0"
    assert competing_run_rejected
    assert (run_dir / "trajectory.csv").is_file()
    assert (run_dir / "metrics.csv").is_file()
    assert not (run_dir / ".flight-output-incomplete").exists()


@pytest.mark.parametrize("predator_enabled", [False, True])
def test_flight_experiment_same_seed_produces_identical_output_bytes(
    tmp_path, monkeypatch, predator_enabled
):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "n": 4,
                "dimensions": 3,
                "predator_enabled": predator_enabled,
                "species_mode": "mixed",
            }
        ),
        encoding="utf-8",
    )
    output_a = tmp_path / "first"
    output_b = tmp_path / "second"
    args = iter(
        (
            _valid_run_args(config, output_a),
            _valid_run_args(config, output_b),
        )
    )
    monkeypatch.setattr(module, "parse_args", lambda: next(args))

    module.main()
    module.main()

    run_a = output_a / "config" / "seed0"
    run_b = output_b / "config" / "seed0"
    names = ["trajectory.csv", "metrics.csv", "metadata.json"]
    if predator_enabled:
        names.append("predator.csv")
    assert {path.name for path in run_a.iterdir()} == set(names)
    assert {path.name for path in run_b.iterdir()} == set(names)
    assert {
        name: (run_a / name).read_bytes() for name in names
    } == {
        name: (run_b / name).read_bytes() for name in names
    }
