import json

import pytest

from swarm_sim.boids import BoidsParams
from swarm_sim.cli_config import load_experiment_params


def test_load_experiment_params_reports_invalid_utf8_cleanly(tmp_path):
    config = tmp_path / "invalid-config.json"
    config.write_bytes(b'{"n": 1, "noise": "\xff"}')

    with pytest.raises(SystemExit, match="invalid-config.json is not valid UTF-8"):
        load_experiment_params(config, BoidsParams, "boids")


def test_load_experiment_params_accepts_utf8_bom(tmp_path):
    config = tmp_path / "bom-config.json"
    config.write_text(json.dumps({"n": 3}), encoding="utf-8-sig")

    params = load_experiment_params(config, BoidsParams, "boids")

    assert params.n == 3
