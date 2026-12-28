import importlib.util
import hashlib
import json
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
                max_frames=0,
                max_agents_nn=0,
            ),
    )
    monkeypatch.setattr(
        module,
        "load_trajectory",
        lambda *_args, **_kwargs: pytest.fail("trajectory should not be loaded"),
    )

    with pytest.raises(SystemExit, match=message):
        module.main()


@pytest.mark.parametrize(
    ("wrap", "world_size_text", "max_frames", "max_agents_nn", "expected_world_size"),
    [
        (False, None, 0, 0, None),
        (True, "10,20", 3, 1, [10.0, 20.0]),
    ],
)
def test_calibration_cli_serializes_stats_and_analysis_options(
    tmp_path,
    monkeypatch,
    wrap,
    world_size_text,
    max_frames,
    max_agents_nn,
    expected_world_size,
):
    trajectory = tmp_path / "one_sample.csv"
    trajectory.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,0,0,0,0\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "calibration"
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            wrap=wrap,
            world_size=world_size_text,
            trajectory=trajectory,
            assume_species=None,
            max_frames=max_frames,
            max_agents_nn=max_agents_nn,
            output=output_dir,
        ),
    )

    module.main()

    report_text = (output_dir / "calibration.json").read_text(encoding="utf-8")
    assert "NaN" not in report_text
    report = json.loads(
        report_text,
        parse_constant=lambda value: pytest.fail(f"non-standard JSON value: {value}"),
    )
    assert not (output_dir / ".calibration-output-incomplete").exists()
    assert report["trajectory_sha256"] == hashlib.sha256(
        trajectory.read_bytes()
    ).hexdigest()
    assert report["stats"]["fly"]["turn_rate_mean"] is None
    assert report["stats"]["fly"]["acceleration_mean"] is None
    assert report["analysis"] == {
        "max_frames": max_frames,
        "max_agents_nn": max_agents_nn,
        "wrap": wrap,
        "world_size": expected_world_size,
    }

    stats_csv = (output_dir / "species_stats.csv").read_text(encoding="utf-8")
    assert ",nan" not in stats_csv.lower()
    assert ",," in stats_csv


def test_calibration_cli_does_not_create_output_for_missing_trajectory(
    tmp_path, monkeypatch
):
    output_dir = tmp_path / "calibration"
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            wrap=False,
            world_size=None,
            trajectory=tmp_path / "missing.csv",
            assume_species=None,
            max_frames=0,
            max_agents_nn=0,
            output=output_dir,
        ),
    )

    with pytest.raises(ValueError, match="cannot read trajectory"):
        module.main()

    assert not output_dir.exists()


@pytest.mark.parametrize(
    "failed_name",
    ["calibration.json", "species_stats.csv", "profile_comparison.csv"],
)
def test_calibration_publication_failure_marks_output_incomplete(
    tmp_path, monkeypatch, failed_name
):
    trajectory = tmp_path / "trajectory.csv"
    trajectory.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,0,0,1,0\n"
        "0,0.0,1,fly,1,0,0,1\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "calibration"
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            wrap=False,
            world_size=None,
            trajectory=trajectory,
            assume_species=None,
            max_frames=0,
            max_agents_nn=0,
            output=output_dir,
        ),
    )
    original_replace = module.os.replace

    def fail_selected_replace(source, destination):
        if Path(destination).name == failed_name:
            raise OSError("simulated calibration publication failure")
        return original_replace(source, destination)

    monkeypatch.setattr(module.os, "replace", fail_selected_replace)

    with pytest.raises(OSError, match="simulated calibration publication failure"):
        module.main()

    marker = output_dir / ".calibration-output-incomplete"
    assert marker.is_file()
    assert "Inspect or restore" in marker.read_text(encoding="utf-8")
    assert not any(
        path.name.startswith((".calibration.", ".species_stats.", ".profile_comparison."))
        for path in output_dir.iterdir()
    )

    monkeypatch.setattr(
        module,
        "load_trajectory",
        lambda *_args, **_kwargs: pytest.fail(
            "incomplete output must be rejected before loading trajectory"
        ),
    )
    with pytest.raises(
        RuntimeError,
        match="incomplete calibration output publication detected",
    ):
        module.main()


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("max_frames", -1, "--max-frames must be zero or positive"),
        ("max_agents_nn", -3, "--max-agents-nn must be zero or positive"),
    ],
)
def test_calibration_cli_rejects_negative_subsampling_before_loading(
    monkeypatch, option, value, message
):
    args = {
        "wrap": False,
        "world_size": None,
        "trajectory": Path("missing.csv"),
        "assume_species": None,
        "max_frames": 0,
        "max_agents_nn": 0,
        "output": None,
    }
    args[option] = value
    monkeypatch.setattr(module, "parse_args", lambda: Namespace(**args))
    monkeypatch.setattr(
        module,
        "load_trajectory",
        lambda *_args, **_kwargs: pytest.fail("trajectory should not be loaded"),
    )

    with pytest.raises(SystemExit, match=message):
        module.main()
