import importlib.util
from argparse import Namespace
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
