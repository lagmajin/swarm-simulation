import importlib.util
from argparse import Namespace
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_species.py"
spec = importlib.util.spec_from_file_location("calibrate_species_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    ("world_size", "message"),
    [
        ("10,not-a-number", "comma-separated list of positive numbers"),
        ("10,,20", "comma-separated list of positive numbers"),
        ("10,nan", "finite positive numbers"),
        ("10,0", "finite positive numbers"),
    ],
)
def test_calibration_cli_rejects_invalid_world_size_before_loading(
    monkeypatch, world_size, message
):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            wrap=True,
            world_size=world_size,
            trajectory=Path("missing.csv"),
            assume_species=None,
        ),
    )
    monkeypatch.setattr(
        module,
        "load_trajectory",
        lambda *_args, **_kwargs: pytest.fail("trajectory should not be loaded"),
    )

    with pytest.raises(SystemExit, match=message):
        module.main()
