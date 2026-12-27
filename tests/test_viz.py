from pathlib import Path

import numpy as np
import pytest

from swarm_sim.boids import BoidsParams
from swarm_sim.viz import save_animation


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
