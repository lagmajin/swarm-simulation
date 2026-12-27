import importlib.util
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_rebound_ablation.py"
spec = importlib.util.spec_from_file_location("run_rebound_ablation_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_rebound_alignment_uses_wrapped_nearest_leader():
    sim = SimpleNamespace(
        positions=np.asarray([[0.1, 5.0], [9.9, 5.0], [5.0, 5.0]]),
        velocities=np.asarray([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]),
        params=module.FlightParams(
            n=3,
            dimensions=2,
            world_size=(10.0, 10.0),
            boundary="wrap",
        ),
    )

    alignment = module.former_leader_alignment(sim, np.asarray([False, True, True]))

    assert alignment == pytest.approx(1.0)


def test_rebound_alignment_ranks_very_large_distances_safely():
    sim = SimpleNamespace(
        positions=np.asarray([[1.7e308, 0.0], [1.6e308, 0.0], [0.0, 0.0]]),
        velocities=np.asarray([[-1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
        params=module.FlightParams(n=3, dimensions=2, boundary="open"),
    )

    alignment = module.former_leader_alignment(
        sim, np.asarray([True, True, False])
    )

    assert alignment == pytest.approx(1.0)


def test_rebound_run_condition_always_snapshots_final_step():
    params = module.FlightParams(
        n=4,
        dimensions=2,
        leader_enabled=True,
        leader_fraction=0.5,
    )

    _series, snapshots = module.run_condition(
        params,
        condition="full",
        seed=3,
        steps=3,
        removal_step=1,
        snapshot_every=2,
    )

    assert [snapshot[0] for snapshot in snapshots] == [0, 2, 3]


@pytest.mark.parametrize(
    "horizons",
    ["", "0,,10", "0,-1", "0,+1", "1_0", "0x10", "0,10,0"],
)
def test_rebound_ablation_rejects_invalid_horizons_before_loading_config(
    monkeypatch, horizons
):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds="0",
            steps=10,
            removal_step=5,
            horizons=horizons,
            snapshot_every=1,
            config=Path("missing.json"),
            output=Path("unused"),
        ),
    )

    expected = (
        "must not contain duplicates"
        if horizons == "0,10,0"
        else "comma-separated list of non-negative integers"
    )
    with pytest.raises(SystemExit, match=expected):
        module.main()


@pytest.mark.parametrize(
    "seeds",
    ["", "0,,1", "foo,1", "-1,2", "+1", "1_0", "0x10"],
)
def test_rebound_ablation_rejects_invalid_seeds_before_loading_config(
    monkeypatch, seeds
):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds=seeds,
            steps=10,
            removal_step=5,
            horizons="0,10",
            snapshot_every=1,
            config=Path("missing.json"),
            output=Path("unused"),
        ),
    )

    with pytest.raises(
        SystemExit, match="seeds must be a comma-separated list of non-negative integers"
    ):
        module.main()


def test_rebound_ablation_rejects_duplicate_seeds_before_loading_config(monkeypatch):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds="0,1, 0",
            steps=10,
            removal_step=5,
            horizons="0,10",
            snapshot_every=1,
            config=Path("missing.json"),
            output=Path("unused"),
        ),
    )

    with pytest.raises(SystemExit, match="seeds must not contain duplicates"):
        module.main()


def test_rebound_pre_removal_window_clamps_to_available_series():
    series = [
        {"step": 0.0, "polarization": 0.2},
        {"step": 1.0, "polarization": 0.4},
        {"step": 2.0, "polarization": 0.6},
    ]

    result = module.window_mean(
        series,
        "polarization",
        max(0, 2 - 50),
        2,
    )

    assert result == pytest.approx(0.3)
    assert module.window_valid_samples(
        series,
        "polarization",
        max(0, 2 - 50),
        2,
    ) == 2


def test_rebound_window_valid_samples_excludes_nonfinite_and_end_boundary():
    series = [
        {"step": 0.0, "value": 1.0},
        {"step": 1.0, "value": float("nan")},
        {"step": 2.0, "value": 3.0},
    ]

    assert module.window_valid_samples(series, "value", 0, 2) == 1
