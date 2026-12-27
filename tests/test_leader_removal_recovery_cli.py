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
