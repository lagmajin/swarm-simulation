import importlib.util
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_rebound_mechanism.py"
spec = importlib.util.spec_from_file_location("run_rebound_mechanism_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_rebound_mechanism_alignment_uses_wrapped_nearest_leader():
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


def test_rebound_mechanism_alignment_preserves_extreme_finite_headings():
    sim = SimpleNamespace(
        positions=np.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
        velocities=np.asarray(
            [[1.7e308, 0.0], [1.7e308, 1.7e308], [0.0, 1.7e308]]
        ),
        params=module.FlightParams(n=3, dimensions=2, boundary="open"),
    )

    alignment = module.former_leader_alignment(sim, np.asarray([True, False, False]))

    assert alignment == pytest.approx(0.5 * np.sqrt(0.5))


def test_rebound_mechanism_selects_nearest_leader_when_distances_are_huge():
    sim = SimpleNamespace(
        positions=np.asarray([[1.7e308, 0.0], [1.6e308, 0.0], [0.0, 0.0]]),
        velocities=np.asarray([[-1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
        params=module.FlightParams(n=3, dimensions=2, boundary="open"),
    )

    alignment = module.former_leader_alignment(sim, np.asarray([True, True, False]))

    assert alignment == pytest.approx(1.0)


def test_rebound_mechanism_run_condition_always_snapshots_final_step():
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


def test_rebound_trajectory_write_failure_preserves_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "trajectory.csv"
    path.write_text("previous complete trajectory\n", encoding="utf-8")
    params = module.FlightParams(n=1, dimensions=2)
    snapshots = [
        (
            0,
            np.asarray([[1.0, 2.0]]),
            np.asarray([[0.5, 0.0]]),
            ["fly"],
            ["follower"],
        )
    ]

    def fail_replace(_source, _destination):
        raise OSError("simulated trajectory publication failure")

    monkeypatch.setattr(module.os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated trajectory publication failure"):
        module.save_trajectory(path, snapshots, params, seed=0)

    assert path.read_text(encoding="utf-8") == "previous complete trajectory\n"
    assert sorted(item.name for item in tmp_path.iterdir()) == ["trajectory.csv"]


@pytest.mark.parametrize(
    "seeds",
    ["", "0,,2", "0,not-an-int", "0,-2", "+1", "1_0", "0x10"],
)
def test_rebound_mechanism_rejects_invalid_seed_lists_before_loading_config(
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


@pytest.mark.parametrize("seeds", ["0,0", "1,2,1"])
def test_rebound_mechanism_rejects_duplicate_seeds_before_loading_config(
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

    with pytest.raises(SystemExit, match="--seeds must not contain duplicates"):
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
def test_rebound_mechanism_rejects_invalid_run_bounds_before_loading_config(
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
