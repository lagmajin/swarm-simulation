import importlib.util
from pathlib import Path

import numpy as np
import pytest

from swarm_sim.calibration import load_trajectory

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_mosquito_trajectories.py"
spec = importlib.util.spec_from_file_location("convert_mosquito", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def write_source(path):
    rows = ["id,datetime,x_cm,y_cm,z_cm,speed_mps,acceleration_mps2,distance_cm"]
    samples = [
        ("a", "2025-01-31 17:00:00.000000", 0.0, 0.0, 100.0, 1.0, 0.0, 0.0),
        ("a", "2025-01-31 17:00:00.010000", 1.0, 0.0, 100.0, 1.0, 0.0, 0.0),
        ("a", "2025-01-31 17:00:00.020000", 2.0, 0.0, 100.0, 1.0, 0.0, 0.0),
        ("b", "2025-01-31 17:00:00.000000", 500.0, 0.0, 100.0, 0.0, 0.0, 0.0),
        ("b", "2025-01-31 17:00:00.010000", 500.0, 0.0, 100.0, 0.0, 0.0, 0.0),
        ("b", "2025-01-31 17:00:00.020000", 500.0, 0.0, 100.0, 0.0, 0.0, 0.0),
    ]
    for row in samples:
        rows.append(",".join(str(value) for value in row))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_mosquito_conversion_produces_loadable_trajectory(tmp_path):
    source = tmp_path / "mosquito.csv"
    write_source(source)
    output = tmp_path / "converted_mosquito.csv"
    provenance = module.convert_source(source, output)
    assert provenance["rows_written"] == 6

    data = load_trajectory(str(output))
    assert data.dimensions == 3
    assert set(data.species_by_agent.values()) == {"mosquito"}
    # Positions are converted from centimetres to metres.
    first = data.frames[0][0][0]
    assert first[0] == pytest.approx(0.0)
    assert first[2] == pytest.approx(1.0)
    # Velocities are derived from successive positions of the same agent.
    agent0_steps = sorted(step for step in data.steps if 0 in data.frames[step])
    velocities = [data.frames[step][0][1] for step in agent0_steps]
    assert velocities[0][0] == pytest.approx(1.0)
    assert velocities[1][0] == pytest.approx(1.0)
    # Last sample of each agent has no successor velocity.
    assert np.allclose(velocities[2], np.zeros(3))
    # Steps are assigned from the sorted unique datetimes.
    assert data.steps == [0, 1, 2]
