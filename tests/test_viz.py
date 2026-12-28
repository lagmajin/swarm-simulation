from pathlib import Path
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from swarm_sim.boids import Boids, BoidsParams
from swarm_sim import viz
from swarm_sim.metrics import summary
from swarm_sim.viz import plot_metrics, save_animation


@pytest.mark.parametrize(
    ("positions", "velocities", "fps", "message"),
    [
        ([], [], 20, "at least one recorded frame"),
        ([np.zeros((2, 2))], [], 20, "same frame count"),
        ([np.zeros((2, 2))], [np.zeros((2, 2))], 0, "fps must be a positive integer"),
        ([np.zeros((2, 2))], [np.zeros((2, 2))], 1.5, "fps must be a positive integer"),
        ([np.zeros((2, 2))], [np.zeros((2, 2))], True, "fps must be a positive integer"),
    ],
)
def test_save_animation_rejects_invalid_inputs(
    tmp_path: Path, positions, velocities, fps, message
):
    with pytest.raises(ValueError, match=message):
        save_animation(
            tmp_path / "animation.gif",
            positions,
            velocities,
            BoidsParams(n=2),
            fps=fps,
        )


def test_save_animation_rejects_non_gif_suffix_before_figure_creation(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        viz.plt,
        "subplots",
        lambda *_args, **_kwargs: pytest.fail(
            "figure allocated before suffix validation"
        ),
    )

    with pytest.raises(ValueError, match="must use a .gif suffix"):
        save_animation(
            tmp_path / "animation.png",
            [np.zeros((2, 2))],
            [np.zeros((2, 2))],
            BoidsParams(n=2),
        )


def test_save_animation_rejects_unrepresentable_gif_frame_rate_before_figure(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        viz.plt,
        "subplots",
        lambda *_args, **_kwargs: pytest.fail(
            "figure allocated before GIF frame-rate validation"
        ),
    )

    with pytest.raises(ValueError, match="fps must not exceed 100"):
        save_animation(
            tmp_path / "animation.gif",
            [np.zeros((2, 2))],
            [np.zeros((2, 2))],
            BoidsParams(n=2),
            fps=200,
        )


def test_save_snapshot_rejects_non_png_suffix_before_figure_creation(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        viz.plt,
        "subplots",
        lambda *_args, **_kwargs: pytest.fail(
            "figure allocated before suffix validation"
        ),
    )

    with pytest.raises(ValueError, match="must use a .png suffix"):
        viz.save_snapshot(
            tmp_path / "snapshot.jpg",
            Boids(BoidsParams(n=2), seed=5),
        )


def test_save_animation_closes_figure_when_writer_fails(tmp_path, monkeypatch):
    class FailingAnimation:
        def __init__(self, *_args, **_kwargs):
            pass

        def save(self, path, **_kwargs):
            Path(path).write_bytes(b"partial GIF")
            raise OSError("simulated encoder failure")

    monkeypatch.setattr(viz, "FuncAnimation", FailingAnimation)
    initial_figures = set(viz.plt.get_fignums())
    frames = [np.zeros((2, 2))]
    destination = tmp_path / "animation.gif"
    destination.write_bytes(b"previous complete GIF")

    with pytest.raises(OSError, match="simulated encoder failure"):
        save_animation(
            destination,
            frames,
            frames,
            BoidsParams(n=2),
        )

    assert set(viz.plt.get_fignums()) == initial_figures
    assert destination.read_bytes() == b"previous complete GIF"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["animation.gif"]


def test_save_animation_atomically_writes_valid_gif(tmp_path):
    frames = [
        np.asarray([[1.0, 1.0], [2.0, 2.0]]),
        np.asarray([[1.5, 1.0], [2.5, 2.0]]),
    ]
    velocities = [
        np.asarray([[1.0, 0.0], [0.0, 1.0]]),
        np.asarray([[1.0, 0.0], [0.0, 1.0]]),
    ]
    destination = tmp_path / "animation.gif"

    save_animation(destination, frames, velocities, BoidsParams(n=2))

    assert destination.read_bytes().startswith(b"GIF")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["animation.gif"]


def test_visualization_saves_create_missing_parent_directories(tmp_path):
    sim = Boids(BoidsParams(n=2), seed=7)
    snapshot = tmp_path / "nested" / "snapshots" / "frame.png"
    animation = tmp_path / "nested" / "animations" / "run.gif"
    positions = [sim.positions.copy()]
    velocities = [sim.velocities.copy()]

    viz.save_snapshot(snapshot, sim)
    save_animation(animation, positions, velocities, sim.params)

    assert snapshot.is_file()
    assert snapshot.read_bytes().startswith(b"\x89PNG")
    assert animation.is_file()
    assert animation.read_bytes().startswith(b"GIF")


@pytest.mark.parametrize(
    ("positions", "velocities", "message"),
    [
        ([[[0.0, 0.0], [0.0, 0.0]]], [np.zeros((2, 2))], "frame 0 .* shape"),
        ([np.zeros((2, 2)), np.zeros((1, 2))], [np.zeros((2, 2))] * 2, "frame 1 .* shape"),
        ([np.zeros((2, 2))] * 2, [np.zeros((2, 2)), np.asarray([[0.0, 0.0], [np.inf, 0.0]])], "frame 1 .* finite"),
    ],
)
def test_save_animation_rejects_invalid_frame_before_allocating_figure(
    tmp_path, positions, velocities, message
):
    initial_figures = set(viz.plt.get_fignums())

    with pytest.raises(ValueError, match=message):
        save_animation(
            tmp_path / "animation.gif",
            positions,
            velocities,
            BoidsParams(n=2),
        )

    assert set(viz.plt.get_fignums()) == initial_figures


@pytest.mark.parametrize(
    ("history", "message"),
    [
        ([], "at least one history record"),
        ([None], "record 0 must be a mapping"),
        ([42], "record 0 must be a mapping"),
        ([{"step": 0.0}], "record 0 is missing required fields"),
        (
            [
                {
                    "step": 0.0,
                    "polarization": 0.2,
                    "mean_nn_distance": 1.0,
                    "mean_neighbors": 2.0,
                },
                {"step": 1.0, "polarization": 0.3},
            ],
            "record 1 is missing required fields",
        ),
    ],
)
def test_plot_metrics_rejects_empty_or_incomplete_history(tmp_path, history, message):
    with pytest.raises(ValueError, match=message):
        plot_metrics(history, tmp_path / "metrics.png")


@pytest.mark.parametrize(
    ("history", "message"),
    [
        (
            [
                {
                    "step": 0.0,
                    "polarization": 0.1,
                    "mean_nn_distance": 1.0,
                    "mean_neighbors": 2.0,
                },
                {
                    "step": 0.0,
                    "polarization": 0.2,
                    "mean_nn_distance": 1.1,
                    "mean_neighbors": 2.1,
                },
            ],
            "strictly increasing",
        ),
        (
            [
                {
                    "step": float("inf"),
                    "polarization": 0.1,
                    "mean_nn_distance": 1.0,
                    "mean_neighbors": 2.0,
                }
            ],
            "invalid step",
        ),
        (
            [
                {
                    "step": 0.0,
                    "polarization": "aligned",
                    "mean_nn_distance": 1.0,
                    "mean_neighbors": 2.0,
                }
            ],
            "non-numeric polarization",
        ),
        (
            [
                {
                    "step": 10**1000,
                    "polarization": 0.1,
                    "mean_nn_distance": 1.0,
                    "mean_neighbors": 2.0,
                }
            ],
            "invalid step",
        ),
    ],
)
def test_plot_metrics_rejects_invalid_step_order_and_value_types(
    tmp_path, history, message
):
    with pytest.raises(ValueError, match=message):
        plot_metrics(history, tmp_path / "metrics.png")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("polarization", float("nan")),
        ("mean_nn_distance", float("inf")),
        ("mean_neighbors", float("-inf")),
        ("mean_neighbors", 10**1000),
    ],
)
def test_plot_metrics_rejects_non_finite_metric_values_before_plotting(
    tmp_path, monkeypatch, field, value
):
    history = [
        {
            "step": 0.0,
            "polarization": 0.2,
            "mean_nn_distance": 1.0,
            "mean_neighbors": 2.0,
        }
    ]
    history[0][field] = value
    monkeypatch.setattr(
        viz.plt,
        "subplots",
        lambda *_args, **_kwargs: pytest.fail("plot allocated before validation"),
    )

    with pytest.raises(ValueError, match=f"non-finite {field}"):
        plot_metrics(history, tmp_path / "metrics.png")


def test_plot_metrics_accepts_undefined_single_agent_neighbor_distance(tmp_path):
    sim = Boids(BoidsParams(n=1), seed=3)
    history = [summary(sim)]

    output = tmp_path / "single_agent_metrics.png"
    plot_metrics(history, output)

    assert output.exists()
    assert output.stat().st_size > 0


def test_plot_metrics_closes_figure_when_png_write_fails(tmp_path, monkeypatch):
    history = [
        {
            "step": 0.0,
            "polarization": 0.2,
            "mean_nn_distance": 1.0,
            "mean_neighbors": 2.0,
        }
    ]
    initial_figures = set(viz.plt.get_fignums())

    def fail_savefig(*_args, **_kwargs):
        raise OSError("simulated plot write failure")

    monkeypatch.setattr(viz.plt.Figure, "savefig", fail_savefig)

    with pytest.raises(OSError, match="simulated plot write failure"):
        plot_metrics(history, tmp_path / "metrics.png")

    assert set(viz.plt.get_fignums()) == initial_figures


def test_save_snapshot_closes_figure_when_png_write_fails(tmp_path, monkeypatch):
    sim = Boids(BoidsParams(n=2), seed=1)
    initial_figures = set(viz.plt.get_fignums())

    def fail_savefig(*_args, **_kwargs):
        raise OSError("simulated PNG write failure")

    monkeypatch.setattr(viz.plt.Figure, "savefig", fail_savefig)

    with pytest.raises(OSError, match="simulated PNG write failure"):
        viz.save_snapshot(tmp_path / "snapshot.png", sim)

    assert set(viz.plt.get_fignums()) == initial_figures


def test_save_snapshot_preserves_existing_png_on_partial_write_failure(
    tmp_path, monkeypatch
):
    sim = Boids(BoidsParams(n=2), seed=1)
    destination = tmp_path / "snapshot.png"
    destination.write_bytes(b"previous complete image")

    def fail_after_partial_write(_figure, path, **_kwargs):
        Path(path).write_bytes(b"partial image")
        raise OSError("simulated interrupted PNG write")

    monkeypatch.setattr(viz.plt.Figure, "savefig", fail_after_partial_write)

    with pytest.raises(OSError, match="simulated interrupted PNG write"):
        viz.save_snapshot(destination, sim)

    assert destination.read_bytes() == b"previous complete image"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["snapshot.png"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("positions", None, "must have shape"),
        ("velocities", [[0.0, 0.0], [0.0, 0.0]], "must have shape"),
        ("positions", np.zeros((1, 2)), "must have shape"),
        ("velocities", np.asarray([[np.nan, 0.0], [0.0, 0.0]]), "must be finite"),
        (
            "positions",
            np.asarray([["invalid", 0.0], [0.0, 0.0]], dtype=object),
            "must be finite",
        ),
    ],
)
def test_save_snapshot_rejects_invalid_simulation_state(field, value, message):
    sim = Boids(BoidsParams(n=2), seed=1)
    setattr(sim, field, value)

    with pytest.raises(ValueError, match=message):
        viz.save_snapshot(Path("unused.png"), sim)


def test_save_animation_rejects_object_state_with_value_error(tmp_path):
    positions = [np.asarray([["invalid", 0.0], [0.0, 0.0]], dtype=object)]
    velocities = [np.zeros((2, 2))]

    with pytest.raises(
        ValueError, match="frame 0 positions and velocities must be finite"
    ):
        save_animation(
            tmp_path / "invalid.gif",
            positions,
            velocities,
            BoidsParams(n=2),
        )


def test_save_snapshot_with_zero_velocities_emits_no_quiver_runtime_warning(tmp_path):
    sim = Boids(BoidsParams(n=2, min_speed=0.0, max_speed=0.0), seed=1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        viz.save_snapshot(tmp_path / "stationary.png", sim)

    assert not [
        warning
        for warning in caught
        if issubclass(warning.category, RuntimeWarning)
    ]


def test_draw_preserves_heading_for_large_finite_velocities():
    fig, ax = viz.plt.subplots()
    try:
        positions = np.asarray([[1.0, 2.0], [3.0, 4.0]])
        velocities = np.asarray([[1.7e308, 1.7e308], [0.0, -1.7e308]])

        viz._draw(ax, positions, velocities, BoidsParams(n=2))

        quiver = ax.collections[0]
        assert quiver.U == pytest.approx([2.8 / np.sqrt(2.0), 0.0])
        assert quiver.V == pytest.approx([2.8 / np.sqrt(2.0), -2.8])
        assert np.all(np.isfinite(quiver.get_array()))
        assert np.all(quiver.get_array() <= BoidsParams(n=2).max_speed)
    finally:
        viz.plt.close(fig)
