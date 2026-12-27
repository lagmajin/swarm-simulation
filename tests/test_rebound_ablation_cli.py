import importlib.util
from argparse import Namespace
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_rebound_ablation.py"
spec = importlib.util.spec_from_file_location("run_rebound_ablation_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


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
