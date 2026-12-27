import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_experiment.py"
spec = importlib.util.spec_from_file_location("run_experiment_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"steps": -1}, "--steps must be non-negative"),
        ({"snapshot_every": 0}, "--snapshot-every must be positive"),
        ({"snapshot_every": -2}, "--snapshot-every must be positive"),
        ({"seed": -1}, "--seed must be non-negative"),
        ({"n": 0}, "--n must be positive"),
        ({"n": -10}, "--n must be positive"),
    ],
)
def test_boids_experiment_rejects_invalid_run_args_before_loading_config(
    monkeypatch, overrides, message
):
    args = {
        "steps": 1,
        "snapshot_every": 1,
        "seed": 0,
        "n": None,
        "config": Path("missing.json"),
        "output": Path("unused"),
        "no_animation": True,
    }
    args.update(overrides)
    monkeypatch.setattr(module, "parse_args", lambda: Namespace(**args))

    with pytest.raises(SystemExit, match=message):
        module.main()


def _valid_args(config: Path, output: Path) -> Namespace:
    return Namespace(
        steps=1,
        snapshot_every=1,
        seed=0,
        n=None,
        config=config,
        output=output,
        no_animation=True,
    )


def test_boids_load_params_defaults_when_config_missing(tmp_path):
    params = module.load_params(tmp_path / "does_not_exist.json")
    assert isinstance(params, module.BoidsParams)


def test_boids_experiment_invalid_json_exits_cleanly(tmp_path, monkeypatch):
    config = tmp_path / "bad.json"
    config.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(
        module, "parse_args", lambda: _valid_args(config, tmp_path / "out")
    )

    with pytest.raises(SystemExit, match="invalid JSON"):
        module.main()


def test_boids_experiment_invalid_config_value_exits_cleanly(tmp_path, monkeypatch):
    config = tmp_path / "bad_value.json"
    config.write_text(json.dumps({"n": -5}), encoding="utf-8")
    monkeypatch.setattr(
        module, "parse_args", lambda: _valid_args(config, tmp_path / "out")
    )

    with pytest.raises(SystemExit, match="invalid boids config"):
        module.main()


def test_boids_experiment_unknown_config_key_exits_cleanly(tmp_path, monkeypatch):
    config = tmp_path / "unknown_key.json"
    config.write_text(json.dumps({"unexpected_param": 1}), encoding="utf-8")
    monkeypatch.setattr(
        module, "parse_args", lambda: _valid_args(config, tmp_path / "out")
    )

    with pytest.raises(SystemExit, match="invalid boids config"):
        module.main()


def test_boids_load_params_accepts_utf8_bom(tmp_path):
    config = tmp_path / "bom.json"
    config.write_text(json.dumps({"n": 12}), encoding="utf-8-sig")

    params = module.load_params(config)

    assert params.n == 12
