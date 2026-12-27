import importlib.util
from argparse import Namespace
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_species_ablation.py"
spec = importlib.util.spec_from_file_location("run_species_ablation_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    ("seeds", "message"),
    [
        ("", "comma-separated list of non-negative integers"),
        ("0,,2", "comma-separated list of non-negative integers"),
        ("0,not-an-int", "comma-separated list of non-negative integers"),
        ("0,-2", "only non-negative integers"),
    ],
)
def test_species_ablation_rejects_invalid_seeds_before_loading_config(
    monkeypatch, seeds, message
):
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds=seeds,
            steps=10,
            config=Path("missing.json"),
            n=None,
            output=Path("unused"),
        ),
    )

    with pytest.raises(SystemExit, match=message):
        module.main()
