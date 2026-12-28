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


def test_load_experiment_params_reports_constructor_overflow_cleanly(tmp_path):
    config = tmp_path / "overflowing-config.json"
    config.write_text("{}", encoding="utf-8")

    class OverflowingParams:
        def __init__(self, **_kwargs):
            raise OverflowError("numeric conversion overflow")

    with pytest.raises(
        SystemExit,
        match="invalid boids config .*numeric conversion overflow",
    ):
        load_experiment_params(config, OverflowingParams, "boids")


@pytest.mark.parametrize(
    "text",
    [
        '{"n": 2, "n": 3}',
        '{"n": 3, "nested": {"value": 1, "value": 2}}',
    ],
)
def test_load_experiment_params_rejects_duplicate_json_keys(tmp_path, text):
    config = tmp_path / "duplicate-key.json"
    config.write_text(text, encoding="utf-8")

    with pytest.raises(SystemExit, match="duplicate JSON key '"):
        load_experiment_params(config, BoidsParams, "boids")


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_load_experiment_params_rejects_nonstandard_json_constants(
    tmp_path, constant
):
    config = tmp_path / "nonstandard-number.json"
    config.write_text(f'{{"n": 2, "noise": {constant}}}', encoding="utf-8")

    with pytest.raises(SystemExit, match=f"invalid JSON.*{constant}"):
        load_experiment_params(config, BoidsParams, "boids")


def test_load_experiment_params_reports_excessive_json_nesting_cleanly(tmp_path):
    config = tmp_path / "deeply-nested-config.json"
    depth = 20_000
    config.write_text(
        '{"n": 2, "unused": ' + "[" * depth + "0" + "]" * depth + "}",
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="invalid JSON.*nesting"):
        load_experiment_params(config, BoidsParams, "boids")


@pytest.mark.parametrize("text", ["[]", "null", "5", "true", '"boids"'])
def test_load_experiment_params_rejects_non_object_top_level_json(tmp_path, text):
    config = tmp_path / "non-object-config.json"
    config.write_text(text, encoding="utf-8")

    with pytest.raises(
        SystemExit,
        match="top-level JSON value must be an object",
    ):
        load_experiment_params(config, BoidsParams, "boids")
