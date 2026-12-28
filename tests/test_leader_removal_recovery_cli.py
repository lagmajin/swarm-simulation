import importlib.util
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_leader_removal_recovery.py"
)
spec = importlib.util.spec_from_file_location("run_leader_removal_recovery_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_recovery_run_condition_always_snapshots_final_step():
    params = module.FlightParams(
        n=4,
        dimensions=2,
        leader_enabled=True,
        leader_fraction=0.5,
    )

    _series, snapshots = module.run_condition(
        params,
        seed=3,
        steps=3,
        removal_step=1,
        remove=True,
        snapshot_every=2,
    )

    assert [snapshot[0] for snapshot in snapshots] == [0, 2, 3]


def test_recovery_window_valid_samples_respect_bounds_and_ignore_nan():
    series = [
        {"step": 9.0, "polarization": 0.1},
        {"step": 10.0, "polarization": 0.2},
        {"step": 11.0, "polarization": float("nan")},
        {"step": 12.0, "polarization": 0.4},
    ]

    assert module.window_valid_samples(series, "polarization", 10, 12) == 1


def test_recovery_run_condition_rejects_seed_with_no_selected_leaders():
    params = module.FlightParams(
        n=2,
        dimensions=2,
        leader_enabled=True,
        leader_fraction=0.0,
    )

    with pytest.raises(ValueError, match="requires at least one leader"):
        module.run_condition(
            params,
            seed=3,
            steps=2,
            removal_step=1,
            remove=True,
            snapshot_every=1,
        )


def test_recovery_cli_rejects_duplicate_seeds_before_loading_config(monkeypatch):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds="0,1,0",
            steps=10,
            removal_step=5,
            snapshot_every=1,
            config=Path("missing.json"),
            output=Path("unused"),
        ),
    )

    with pytest.raises(SystemExit, match="--seeds must not contain duplicates"):
        module.main()


@pytest.mark.parametrize(
    "params",
    [
        module.FlightParams(n=2, dimensions=2, leader_enabled=False),
        module.FlightParams(
            n=2, dimensions=2, leader_enabled=True, leader_fraction=0.0
        ),
    ],
)
def test_recovery_cli_rejects_configs_without_leaders_before_output(
    tmp_path, monkeypatch, params
):
    output = tmp_path / "not-created"
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds="0",
            steps=10,
            removal_step=5,
            snapshot_every=1,
            config=Path("config.json"),
            output=output,
        ),
    )
    monkeypatch.setattr(module, "load_experiment_params", lambda *_args: params)

    with pytest.raises(SystemExit, match="requires leader_enabled=true"):
        module.main()

    assert not output.exists()


def test_former_leader_alignment_uses_wrapped_nearest_leader():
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

    alignment = module.former_leader_alignment(
        sim, np.asarray([False, True, True])
    )

    assert alignment == pytest.approx(1.0)


def test_former_leader_alignment_ranks_very_large_distances_safely():
    sim = SimpleNamespace(
        positions=np.asarray([[1.7e308, 0.0], [1.6e308, 0.0], [0.0, 0.0]]),
        velocities=np.asarray([[-1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
        params=module.FlightParams(n=3, dimensions=2, boundary="open"),
    )

    alignment = module.former_leader_alignment(
        sim, np.asarray([True, True, False])
    )

    assert alignment == pytest.approx(1.0)


def test_recovery_pre_removal_windows_include_available_early_steps():
    series = [
        {
            "step": 0.0,
            "polarization": 0.2,
            "former_leader_alignment": 0.1,
        },
        {
            "step": 1.0,
            "polarization": 0.4,
            "former_leader_alignment": 0.3,
        },
        {
            "step": 2.0,
            "polarization": 0.6,
            "former_leader_alignment": 0.5,
        },
    ]

    start = module.pre_removal_start(2)
    assert module.window_mean(series, "polarization", start, 2) == pytest.approx(0.3)
    assert module.window_mean(
        series, "former_leader_alignment", start, 2
    ) == pytest.approx(0.2)


@pytest.mark.parametrize(("removal_step", "expected"), [(1, 0), (50, 0), (51, 1), (300, 250)])
def test_recovery_pre_removal_start_is_clamped_and_keeps_full_window(
    removal_step, expected
):
    assert module.pre_removal_start(removal_step) == expected


@pytest.mark.parametrize(
    "seeds",
    ["", "0,,2", "0,not-an-int", "0,-2", "+1", "1_0", "0x10"],
)
def test_recovery_rejects_invalid_seed_lists_before_loading_config(
    monkeypatch, seeds
):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds=seeds,
            steps=10,
            removal_step=5,
            snapshot_every=1,
            config=Path("missing.json"),
            output=Path("unused"),
        ),
    )

    with pytest.raises(
        SystemExit, match="comma-separated list of non-negative integers"
    ):
        module.main()


@pytest.mark.parametrize(
    ("steps", "removal_step", "snapshot_every", "message"),
    [
        (0, 1, 1, "--steps must be positive"),
        (-1, 1, 1, "--steps must be positive"),
        (5, 0, 1, "--removal-step must be positive and less than --steps"),
        (5, 5, 1, "--removal-step must be positive and less than --steps"),
        (5, 1, 0, "--snapshot-every must be positive"),
    ],
)
def test_recovery_rejects_invalid_run_bounds_before_loading_config(
    monkeypatch, steps, removal_step, snapshot_every, message
):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds="0",
            steps=steps,
            removal_step=removal_step,
            snapshot_every=snapshot_every,
            config=Path("missing.json"),
            output=Path("unused"),
        ),
    )

    with pytest.raises(SystemExit, match=message):
        module.main()
