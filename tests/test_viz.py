from pathlib import Path

import numpy as np
import pytest

from swarm_sim.boids import BoidsParams
from swarm_sim import viz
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


def test_save_animation_closes_figure_when_writer_fails(tmp_path, monkeypatch):
    class FailingAnimation:
        def __init__(self, *_args, **_kwargs):
            pass

        def save(self, *_args, **_kwargs):
            raise OSError("simulated encoder failure")

    monkeypatch.setattr(viz, "FuncAnimation", FailingAnimation)
    initial_figures = set(viz.plt.get_fignums())
    frames = [np.zeros((2, 2))]

    with pytest.raises(OSError, match="simulated encoder failure"):
        save_animation(
            tmp_path / "animation.gif",
            frames,
            frames,
            BoidsParams(n=2),
        )

    assert set(viz.plt.get_fignums()) == initial_figures


@pytest.mark.parametrize(
    ("history", "message"),
    [
        ([], "at least one history record"),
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
