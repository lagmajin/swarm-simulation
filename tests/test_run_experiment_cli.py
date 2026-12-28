import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_experiment.py"
spec = importlib.util.spec_from_file_location("run_experiment_cli", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"steps": -1}, "--steps must be non-negative"),
        ({"snapshot_every": 0}, "--snapshot-every must be positive"),
        ({"snapshot_every": -2}, "--snapshot-every must be positive"),
        ({"seed": -1}, "--seed must be non-negative"),
        ({"n": 0}, "--n must be positive"),
        ({"n": -10}, "--n must be positive"),
    ],
)
def test_boids_experiment_rejects_invalid_run_args_before_loading_config(
    monkeypatch, overrides, message
):
    args = {
        "steps": 1,
        "snapshot_every": 1,
        "seed": 0,
        "n": None,
        "config": Path("missing.json"),
        "output": Path("unused"),
        "no_animation": True,
    }
    args.update(overrides)
    monkeypatch.setattr(module, "parse_args", lambda: Namespace(**args))

    with pytest.raises(SystemExit, match=message):
        module.main()


def _valid_args(config: Path, output: Path) -> Namespace:
    return Namespace(
        steps=1,
        snapshot_every=1,
        seed=0,
        n=None,
        config=config,
        output=output,
        no_animation=True,
    )


def test_boids_load_params_rejects_missing_config(tmp_path):
    config = tmp_path / "does_not_exist.json"

    with pytest.raises(SystemExit, match="cannot read config"):
        module.load_params(config)


def test_boids_experiment_invalid_json_exits_cleanly(tmp_path, monkeypatch):
    config = tmp_path / "bad.json"
    config.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(
        module, "parse_args", lambda: _valid_args(config, tmp_path / "out")
    )

    with pytest.raises(SystemExit, match="invalid JSON"):
        module.main()


def test_boids_experiment_invalid_config_value_exits_cleanly(tmp_path, monkeypatch):
    config = tmp_path / "bad_value.json"
    config.write_text(json.dumps({"n": -5}), encoding="utf-8")
    monkeypatch.setattr(
        module, "parse_args", lambda: _valid_args(config, tmp_path / "out")
    )

    with pytest.raises(SystemExit, match="invalid boids config"):
        module.main()


def test_boids_experiment_unknown_config_key_exits_cleanly(tmp_path, monkeypatch):
    config = tmp_path / "unknown_key.json"
    config.write_text(json.dumps({"unexpected_param": 1}), encoding="utf-8")
    monkeypatch.setattr(
        module, "parse_args", lambda: _valid_args(config, tmp_path / "out")
    )

    with pytest.raises(SystemExit, match="invalid boids config"):
        module.main()


def test_boids_metrics_csv_write_failure_preserves_previous_file(
    tmp_path, monkeypatch
):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n": 2}), encoding="utf-8")
    output = tmp_path / "output"
    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            steps=1,
            snapshot_every=1,
            seed=0,
            n=None,
            config=config,
            output=output,
            no_animation=True,
        ),
    )
    destination = output / "seed0" / "metrics.csv"
    destination.parent.mkdir(parents=True)
    destination.write_text("previous complete metrics\n", encoding="utf-8")

    def fail_after_partial_write(path, *_args, **_kwargs):
        Path(path).write_text("partial metrics\n", encoding="utf-8")
        raise OSError("simulated metrics write failure")

    monkeypatch.setattr(module.np, "savetxt", fail_after_partial_write)

    with pytest.raises(OSError, match="simulated metrics write failure"):
        module.main()

    assert destination.read_text(encoding="utf-8") == "previous complete metrics\n"
    assert sorted(path.name for path in destination.parent.iterdir()) == [
        ".boids-output-incomplete",
        "metrics.csv",
    ]


def test_boids_metadata_write_failure_preserves_previous_file(tmp_path, monkeypatch):
    destination = tmp_path / "metadata.json"
    destination.write_text('{"previous": true}\n', encoding="utf-8")
    original_replace = module.os.replace

    def fail_metadata_replace(source, target):
        if Path(target) == destination:
            raise OSError("simulated metadata publication failure")
        return original_replace(source, target)

    monkeypatch.setattr(module.os, "replace", fail_metadata_replace)

    with pytest.raises(OSError, match="simulated metadata publication failure"):
        module._save_json_atomic(destination, {"run": 1})

    assert destination.read_text(encoding="utf-8") == '{"previous": true}\n'
    assert sorted(path.name for path in tmp_path.iterdir()) == ["metadata.json"]


def test_boids_load_params_accepts_utf8_bom(tmp_path):
    config = tmp_path / "bom.json"
    config.write_text(json.dumps({"n": 12}), encoding="utf-8-sig")

    params = module.load_params(config)

    assert params.n == 12


def test_boids_experiment_runs_end_to_end_and_writes_outputs(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n": 6}), encoding="utf-8")
    output = tmp_path / "out"
    args = _valid_args(config, output)
    args.steps = 3
    monkeypatch.setattr(module, "parse_args", lambda: args)

    module.main()

    run_dir = output / "seed0"
    metrics = run_dir / "metrics.csv"
    assert metrics.exists()
    lines = metrics.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5  # header plus one row per recorded step (0..3)
    assert "mean_nn_distance" in lines[0]
    assert (run_dir / "metrics.png").exists()
    assert (run_dir / "final_state.png").exists()
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["model"] == "swarm_sim.boids.Boids"
    assert metadata["seed"] == 0
    assert metadata["steps"] == 3
    assert metadata["snapshot_every"] == 1
    assert metadata["animation_enabled"] is False
    assert metadata["params"]["n"] == 6
    assert not (run_dir / ".boids-output-incomplete").exists()


def test_boids_animation_history_always_includes_final_step(tmp_path, monkeypatch):
    import numpy as np

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n": 6}), encoding="utf-8")
    output = tmp_path / "out"
    args = _valid_args(config, output)
    args.steps = 3
    args.snapshot_every = 2
    args.no_animation = False
    monkeypatch.setattr(module, "parse_args", lambda: args)
    captured = {}

    def capture_animation(path, positions, velocities, params):
        captured["positions"] = positions
        captured["velocities"] = velocities
        captured["params"] = params

    monkeypatch.setattr(module, "save_animation", capture_animation)

    module.main()

    assert len(captured["positions"]) == 3
    assert len(captured["velocities"]) == 3
    expected = module.Boids(module.load_params(config), seed=0)
    for _ in range(args.steps):
        expected.step()
    np.testing.assert_array_equal(captured["positions"][-1], expected.positions)
    np.testing.assert_array_equal(captured["velocities"][-1], expected.velocities)


def test_no_animation_rerun_removes_stale_gif_and_updates_metadata(
    tmp_path, monkeypatch
):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n": 4}), encoding="utf-8")
    output = tmp_path / "out"
    args = _valid_args(config, output)
    args.steps = 1
    args.no_animation = False
    monkeypatch.setattr(module, "parse_args", lambda: args)

    def write_test_gif(path, *_args, **_kwargs):
        Path(path).write_bytes(b"GIF89a")

    monkeypatch.setattr(module, "save_animation", write_test_gif)
    module.main()
    run_dir = output / "seed0"
    gif = run_dir / "flock.gif"
    assert gif.read_bytes() == b"GIF89a"

    args.no_animation = True
    module.main()

    assert not gif.exists()
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["animation_enabled"] is False
    assert not (run_dir / ".boids-output-incomplete").exists()


def test_failed_boids_output_publication_blocks_next_run(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"n": 4}), encoding="utf-8")
    output = tmp_path / "out"
    args = _valid_args(config, output)
    args.steps = 1
    monkeypatch.setattr(module, "parse_args", lambda: args)

    def fail_plot(*_args, **_kwargs):
        raise OSError("simulated plot failure")

    monkeypatch.setattr(module, "plot_metrics", fail_plot)

    with pytest.raises(OSError, match="simulated plot failure"):
        module.main()

    run_dir = output / "seed0"
    marker = run_dir / ".boids-output-incomplete"
    assert marker.is_file()
    assert (run_dir / "metrics.csv").is_file()

    def unexpected_simulation(*_args, **_kwargs):
        raise AssertionError("simulation must not start for incomplete outputs")

    monkeypatch.setattr(module, "Boids", unexpected_simulation)
    with pytest.raises(
        RuntimeError,
        match="incomplete Boids output publication detected",
    ):
        module.main()
