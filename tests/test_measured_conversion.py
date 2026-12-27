import importlib.util
from pathlib import Path

from swarm_sim.calibration import estimate_species_stats, load_trajectory

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_vanbreugel_trajectories.py"
spec = importlib.util.spec_from_file_location("convert_vanbreugel", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def write_source(path, start_frame):
    rows = ["x,y,z,xvel,yvel,zvel,time,frame"]
    for index in range(5):
        rows.append(
            f"{index * 0.01},{index * 0.001},0.2,1.0,0.1,0.0,{index * 0.01:.2f},{start_frame + index}"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_conversion_produces_loadable_nonoverlapping_trajectories(tmp_path):
    first = tmp_path / "a.csv"
    second = tmp_path / "b.csv"
    write_source(first, 100)
    write_source(second, 500)
    output = tmp_path / "converted.csv"
    provenance = module.convert_files([first, second], output)
    assert provenance["rows_written"] == 10

    data = load_trajectory(str(output))
    assert data.dimensions == 3
    assert set(data.species_by_agent.values()) == {"fly"}
    # Non-overlapping global steps per agent.
    agent_steps = {
        agent_id: [step for step in data.steps if agent_id in data.frames[step]]
        for agent_id in data.species_by_agent
    }
    assert max(agent_steps[0]) < min(agent_steps[1])
    stats = estimate_species_stats(data)
    assert stats["fly"]["speed_mean"] > 0.9
