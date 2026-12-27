import importlib.util
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_species_ablation.py"
spec = importlib.util.spec_from_file_location("run_species_ablation_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_species_ablation_mean_speed_avoids_individual_norm_overflow():
    velocities = np.asarray([[1.7e308, 1.7e308], [0.0, 0.0]])

    mean_speed = module._mean_speed(velocities)

    assert mean_speed == pytest.approx(np.sqrt(2.0) * 0.5 * 1.7e308)


@pytest.mark.parametrize(
    ("seeds", "message"),
    [
        ("", "comma-separated list of non-negative integers"),
        ("0,,2", "comma-separated list of non-negative integers"),
        ("0,not-an-int", "comma-separated list of non-negative integers"),
        ("+1", "comma-separated list of non-negative integers"),
        ("1_0", "comma-separated list of non-negative integers"),
        (" 0x10 ", "comma-separated list of non-negative integers"),
        ("0,-2", "comma-separated list of non-negative integers"),
        ("1,1", "must not contain duplicates"),
        ("0,2,0", "must not contain duplicates"),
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


@pytest.mark.parametrize(
    ("steps", "n", "message"),
    [
        (0, None, "--steps must be positive"),
        (-1, None, "--steps must be positive"),
        (1, 0, "--n must be positive"),
        (1, -2, "--n must be positive"),
    ],
)
def test_species_ablation_rejects_invalid_run_sizes_before_loading_config(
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


def test_species_ablation_atomic_write_preserves_existing_file_on_replace_failure(
    tmp_path, monkeypatch
):
    destination = tmp_path / "summary.csv"
    destination.write_text("previous result\n", encoding="utf-8")

    def fail_replace(_source, _destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(module.os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated replace failure"):
        module._atomic_write(destination, lambda handle: handle.write("new result\n"))

    assert destination.read_text(encoding="utf-8") == "previous result\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["summary.csv"]


def test_species_ablation_does_not_touch_output_if_simulation_fails(
    tmp_path, monkeypatch
):
    output = tmp_path / "results"
    output.mkdir()
    metadata = output / "metadata.json"
    summary = output / "summary.csv"
    metadata.write_text("old metadata\n", encoding="utf-8")
    summary.write_text("old summary\n", encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            seeds="0",
            steps=1,
            config=config,
            n=None,
            output=output,
        ),
    )

    def fail_simulation(*_args, **_kwargs):
        raise RuntimeError("simulated simulation failure")

    monkeypatch.setattr(module, "run_condition", fail_simulation)

    with pytest.raises(RuntimeError, match="simulated simulation failure"):
        module.main()

    assert metadata.read_text(encoding="utf-8") == "old metadata\n"
    assert summary.read_text(encoding="utf-8") == "old summary\n"
    assert sorted(path.name for path in output.iterdir()) == [
        "metadata.json",
        "summary.csv",
    ]
