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


def test_flight_experiment_trajectory_includes_final_step(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "n": 4,
                "dimensions": 2,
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
            steps=3,
            snapshot_every=2,
            seed=1,
            n=None,
            config=config,
            output=output,
        ),
    )

    module.main()

    trajectory = (
        output / "config" / "seed1" / "trajectory.csv"
    )
    with trajectory.open(encoding="utf-8", newline="") as handle:
        steps = sorted({int(row["step"]) for row in csv.DictReader(handle)})
    assert steps == [0, 2, 3]
