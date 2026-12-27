import importlib.util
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
