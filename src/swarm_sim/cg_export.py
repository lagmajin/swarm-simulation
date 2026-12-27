"""Export 3D point trajectories as simple OBJ proxies for external CG tools.

Each agent becomes a low-poly octahedron stretched along its velocity.  This
is a data bridge for checking coordinates and motion in a CG application; it
is not an insect model and contains no wing animation.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

_OCTAHEDRON_FACES = (
    (0, 2, 4),
    (2, 3, 4),
    (3, 1, 4),
    (1, 0, 4),
    (2, 0, 5),
    (3, 2, 5),
    (1, 3, 5),
    (0, 1, 5),
)


def load_3d_trajectory(path: Path) -> dict[int, list[tuple[int, np.ndarray, np.ndarray]]]:
    """Load a flight trajectory CSV grouped by step; 3D columns are required."""
    grouped: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"step", "agent_id", "x", "y", "z", "v_x", "v_y", "v_z"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"trajectory must contain columns: {sorted(required)}")
        for row in reader:
            position = np.array([float(row["x"]), float(row["y"]), float(row["z"])])
            velocity = np.array([float(row["v_x"]), float(row["v_y"]), float(row["v_z"])])
            step = int(row["step"])
            grouped[step].append((int(row["agent_id"]), position, velocity))
    if not grouped:
        raise ValueError("trajectory contains no rows")
    for agents in grouped.values():
        agents.sort(key=lambda item: item[0])
    return dict(grouped)


def _agent_vertices(position: np.ndarray, velocity: np.ndarray, radius: float) -> np.ndarray:
    forward = velocity.copy()
    norm = np.linalg.norm(forward)
    forward = forward / norm if norm > 1e-12 else np.array([1.0, 0.0, 0.0])
    helper = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(forward, helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    side = np.cross(forward, helper)
    side /= max(np.linalg.norm(side), 1e-12)
    up = np.cross(side, forward)
    offsets = np.array(
        [
            forward,
            -forward,
            side * radius,
            -side * radius,
            up * radius,
            -up * radius,
        ]
    )
    offsets[[0, 1]] *= radius * 2.0
    return position + offsets


def write_step_obj(path: Path, agents: list[tuple[int, np.ndarray, np.ndarray]], radius: float = 0.3) -> None:
    """Write one OBJ frame with one octahedron proxy per agent."""
    lines: list[str] = []
    vertex_offset = 1
    for agent_id, position, velocity in agents:
        vertices = _agent_vertices(position, velocity, radius)
        lines.extend(f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices)
        lines.append(f"o agent_{agent_id}")
        for face in _OCTAHEDRON_FACES:
            indices = " ".join(str(vertex_offset + index) for index in face)
            lines.append(f"f {indices}")
        vertex_offset += len(vertices)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_trajectory_obj(trajectory: Path, output_dir: Path, radius: float = 0.3) -> list[Path]:
    """Export every recorded step as ``step_{step:06d}.obj``."""
    grouped = load_3d_trajectory(trajectory)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for step, agents in sorted(grouped.items()):
        output = output_dir / f"step_{step:06d}.obj"
        write_step_obj(output, agents, radius=radius)
        outputs.append(output)
    return outputs
