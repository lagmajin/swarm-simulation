"""Export 3D point trajectories as simple OBJ proxies for external CG tools.

Each agent becomes a low-poly octahedron stretched along its velocity.  This
is a data bridge for checking coordinates and motion in a CG application; it
is not an insect model and contains no wing animation.
"""

from __future__ import annotations

import csv
import math
import os
import tempfile
from collections import Counter
from collections import defaultdict
from numbers import Integral, Real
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


def _atomic_write_text(path: Path, text: str) -> None:
    """Replace a text file atomically, leaving any prior file intact on error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _stage_text(path: Path, text: str, staging_dir: Path) -> Path:
    """Stage one complete output without retaining all frame text in memory."""
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=staging_dir,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        return temporary_path
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def load_3d_trajectory(path: Path) -> dict[int, list[tuple[int, np.ndarray, np.ndarray]]]:
    """Load a flight trajectory CSV grouped by step; 3D columns are required."""
    path = Path(path)
    grouped: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
    seen: set[tuple[int, int]] = set()
    try:
        handle = path.open(newline="", encoding="utf-8-sig")
    except OSError as error:
        raise ValueError(f"cannot read trajectory {path}: {error}") from error
    with handle:
        try:
            reader = csv.DictReader(handle)
            return _read_3d_trajectory_rows(reader, path, grouped, seen)
        except UnicodeDecodeError as error:
            raise ValueError(f"trajectory {path} is not valid UTF-8") from error


def _read_3d_trajectory_rows(
    reader: csv.DictReader,
    path: Path,
    grouped: dict[int, list[tuple[int, np.ndarray, np.ndarray]]],
    seen: set[tuple[int, int]],
) -> dict[int, list[tuple[int, np.ndarray, np.ndarray]]]:
    """Parse a validated stream of CSV rows into step groups."""
    required = {"step", "agent_id", "x", "y", "z", "v_x", "v_y", "v_z"}
    raw_fieldnames = reader.fieldnames or []
    if not raw_fieldnames or any(
        not name or not name.strip() for name in raw_fieldnames
    ):
        raise ValueError(f"{path.name}: trajectory header contains an empty column name")
    fieldnames = [name.strip() for name in raw_fieldnames]
    duplicates = sorted(
        name for name, count in Counter(fieldnames).items() if count > 1
    )
    if duplicates:
        raise ValueError(
            f"{path.name}: trajectory header contains duplicate columns: {duplicates}"
        )
    reader.fieldnames = fieldnames
    missing = required - set(fieldnames)
    if missing:
        raise ValueError(
            f"{path.name}: trajectory must contain columns: {sorted(missing)}"
        )
    row_number = 1
    for row in reader:
        row_number += 1
        if row.get(None) is None and all(
            value is None or not value.strip() for value in row.values()
        ):
            continue
        if None in row or any(value is None for value in row.values()):
            raise ValueError(
                f"{path.name}: row {row_number} has a different number of values "
                "than the header"
            )
        try:
            step = int(row["step"])
            agent_id = int(row["agent_id"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{path.name}: row {row_number} has invalid integer step or agent_id"
            ) from error
        if step < 0 or agent_id < 0:
            raise ValueError(
                f"{path.name}: row {row_number} has negative step or agent_id"
            )
        key = (step, agent_id)
        if key in seen:
            raise ValueError(
                f"{path.name}: row {row_number} duplicates agent {agent_id} "
                f"at step {step}"
            )
        seen.add(key)
        components: dict[str, float] = {}
        for field in ("x", "y", "z", "v_x", "v_y", "v_z"):
            try:
                components[field] = float(row[field])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{path.name}: row {row_number} has invalid numeric {field} "
                    f"{row[field]!r}"
                ) from error
        position = np.array([components["x"], components["y"], components["z"]])
        velocity = np.array(
            [components["v_x"], components["v_y"], components["v_z"]]
        )
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)):
            for field, value in components.items():
                if not math.isfinite(value):
                    raise ValueError(
                        f"{path.name}: row {row_number} has non-finite numeric {field} "
                        f"{row[field]!r}"
                    )
        grouped[step].append((agent_id, position, velocity))
    if not grouped:
        raise ValueError(f"{path.name}: trajectory contains no rows")
    for agents in grouped.values():
        agents.sort(key=lambda item: item[0])
    first_step = min(grouped)
    expected_agent_ids = {
        agent_id
        for agents in grouped.values()
        for agent_id, _position, _velocity in agents
    }
    for step, agents in sorted(grouped.items()):
        actual_agent_ids = {
            agent_id for agent_id, _position, _velocity in agents
        }
        if actual_agent_ids != expected_agent_ids:
            missing = sorted(expected_agent_ids - actual_agent_ids)
            unexpected = sorted(actual_agent_ids - expected_agent_ids)
            raise ValueError(
                f"{path.name}: step {step} agent coverage differs from step "
                f"{first_step}; missing={missing}, unexpected={unexpected}"
            )
    return dict(grouped)


def _agent_vertices(position: np.ndarray, velocity: np.ndarray, radius: float) -> np.ndarray:
    velocity_scale = np.max(np.abs(velocity))
    if velocity_scale == 0:
        forward = np.array([1.0, 0.0, 0.0])
    else:
        scaled_velocity = velocity / velocity_scale
        scaled_norm = np.linalg.norm(scaled_velocity)
        # Preserve the prior zero-speed fallback without overflowing the norm.
        if velocity_scale <= 1e-12 / scaled_norm:
            forward = np.array([1.0, 0.0, 0.0])
        else:
            forward = scaled_velocity / scaled_norm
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
    path = Path(path)
    if (
        isinstance(radius, bool)
        or not isinstance(radius, Real)
        or not math.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("radius must be finite and positive")
    _atomic_write_text(path, _step_obj_text(agents, radius))


def _step_obj_text(
    agents: list[tuple[int, np.ndarray, np.ndarray]], radius: float
) -> str:
    """Build and validate one OBJ frame before touching its destination."""
    lines: list[str] = []
    vertex_offset = 1
    seen_agent_ids: set[int] = set()
    for agent_id, position, velocity in agents:
        if isinstance(agent_id, bool) or not isinstance(agent_id, Integral):
            raise ValueError("agent_id must be an integer")
        if agent_id < 0:
            raise ValueError("agent_id must be non-negative")
        if agent_id in seen_agent_ids:
            raise ValueError(f"duplicate agent_id {agent_id} in OBJ frame")
        seen_agent_ids.add(int(agent_id))
        position = np.asarray(position, dtype=float)
        velocity = np.asarray(velocity, dtype=float)
        if position.shape != (3,) or velocity.shape != (3,):
            raise ValueError("agent position and velocity must each have 3 components")
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)):
            raise ValueError("agent position and velocity must be finite")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            vertices = _agent_vertices(position, velocity, radius)
        if not np.all(np.isfinite(vertices)):
            raise ValueError("generated OBJ vertices are non-finite")
        lines.extend(f"v {x:.17g} {y:.17g} {z:.17g}" for x, y, z in vertices)
        lines.append(f"o agent_{agent_id}")
        for face in _OCTAHEDRON_FACES:
            indices = " ".join(str(vertex_offset + index) for index in face)
            lines.append(f"f {indices}")
        vertex_offset += len(vertices)
    return "\n".join(lines) + "\n"


def export_trajectory_obj(trajectory: Path, output_dir: Path, radius: float = 0.3) -> list[Path]:
    """Export every recorded step as ``step_{step:06d}.obj``."""
    trajectory = Path(trajectory)
    output_dir = Path(output_dir)
    incomplete_marker = output_dir / ".obj-export-incomplete"
    if incomplete_marker.exists():
        raise RuntimeError(
            f"incomplete OBJ export detected: {incomplete_marker}; inspect or "
            "restore the frame files before removing the marker"
        )
    grouped = load_3d_trajectory(trajectory)
    if (
        isinstance(radius, bool)
        or not isinstance(radius, Real)
        or not math.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("radius must be finite and positive")
    staging_dir = output_dir.parent
    while not staging_dir.exists() and staging_dir != staging_dir.parent:
        staging_dir = staging_dir.parent
    staged: list[tuple[Path, Path]] = []
    try:
        for step, agents in sorted(grouped.items()):
            output = output_dir / f"step_{step:06d}.obj"
            text = _step_obj_text(agents, radius)
            staged.append((output, _stage_text(output, text, staging_dir)))
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            with incomplete_marker.open("x", encoding="utf-8") as handle:
                handle.write(
                    "OBJ frame publication is incomplete. Inspect or restore all "
                    "step_*.obj files before removing this marker.\n"
                )
        except FileExistsError as error:
            raise RuntimeError(
                f"incomplete OBJ export detected: {incomplete_marker}; inspect or "
                "restore the frame files before removing the marker"
            ) from error
        for output, temporary_path in staged:
            os.replace(temporary_path, output)
        incomplete_marker.unlink()
        return [output for output, _temporary_path in staged]
    finally:
        for _output, temporary_path in staged:
            temporary_path.unlink(missing_ok=True)
