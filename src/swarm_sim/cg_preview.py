"""Software-rendered previews for recorded flight trajectories."""

from __future__ import annotations

import csv
from collections.abc import Iterator
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from swarm_sim.calibration import TrajectoryData, load_trajectory

_SPECIES_COLORS = {
    "fly": "#4c78a8",
    "mosquito": "#f58518",
}


def _iter_predator_rows(
    reader: csv.DictReader, path: Path
) -> Iterator[dict[str | None, str | None]]:
    try:
        yield from reader
    except UnicodeDecodeError as error:
        raise ValueError(f"predator trajectory {path} is not valid UTF-8") from error


def _predator_position(
    path: Path,
    step: int,
    dimensions: int,
    expected_time: float | None = None,
) -> np.ndarray:
    path = Path(path)
    try:
        handle = path.open(newline="", encoding="utf-8-sig")
    except OSError as error:
        raise ValueError(f"cannot read predator trajectory {path}: {error}") from error

    with handle:
        reader = csv.DictReader(handle)
        try:
            raw_fields = reader.fieldnames or []
        except UnicodeDecodeError as error:
            raise ValueError(f"predator trajectory {path} is not valid UTF-8") from error
        if not raw_fields or any(not name or not name.strip() for name in raw_fields):
            raise ValueError("predator trajectory header contains an empty column name")
        fields = [name.strip() for name in raw_fields]
        reader.fieldnames = fields
        if len(fields) != len(set(fields)):
            raise ValueError("predator trajectory header contains duplicate columns")
        required = {"step", "time", "x", "y"}
        if not required.issubset(fields):
            raise ValueError(
                f"predator trajectory must contain columns: {sorted(required)}"
            )
        has_z = "z" in fields
        if (3 if has_z else 2) != dimensions:
            raise ValueError(
                "predator and swarm trajectory dimensions must match"
            )

        found: np.ndarray | None = None
        seen_steps: set[int] = set()
        for row_number, row in enumerate(_iter_predator_rows(reader, path), start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(
                    f"predator trajectory row {row_number} has a different "
                    "number of values than the header"
                )
            try:
                row_step = int(row["step"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"predator trajectory row {row_number} has invalid step"
                ) from error
            if row_step < 0:
                raise ValueError(
                    f"predator trajectory row {row_number} has negative step"
                )
            if row_step in seen_steps:
                raise ValueError(f"predator trajectory duplicates step {row_step}")
            seen_steps.add(row_step)
            try:
                position = np.asarray(
                    [float(row[axis]) for axis in (("x", "y", "z") if has_z else ("x", "y"))],
                    dtype=float,
                )
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"predator trajectory step {step} has invalid position"
                ) from error
            try:
                row_time = float(row["time"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"predator trajectory row {row_number} has invalid time"
                ) from error
            if not math.isfinite(row_time):
                raise ValueError(
                    f"predator trajectory step {row_step} time must be finite"
                )
            if not np.all(np.isfinite(position)):
                raise ValueError(
                    f"predator trajectory step {row_step} position must be finite"
                )
            if row_step == step:
                if expected_time is not None and not math.isclose(
                    row_time, expected_time, rel_tol=0.0, abs_tol=1e-9
                ):
                    raise ValueError(
                        f"predator trajectory step {step} has time {row_time}; "
                        f"swarm trajectory time is {expected_time}"
                    )
                found = position
    if found is None:
        raise ValueError(f"predator trajectory has no sample at step {step}")
    return found


def _set_spatial_bounds(axis, positions: np.ndarray, dimensions: int) -> None:
    minima = positions.min(axis=0)
    maxima = positions.max(axis=0)
    centers = minima / 2.0 + maxima / 2.0
    # Halving before subtraction keeps ranges finite for opposite-sign values
    # near the largest representable float.
    half_ranges = np.maximum(maxima / 2.0 - minima / 2.0, 0.5)
    max_float = np.finfo(float).max

    def padded_half_span(half_range: float) -> float:
        return max_float if half_range > max_float / 1.1 else half_range * 1.1

    def finite_limits(center: float, half_span: float) -> tuple[float, float]:
        lower = float(center) - half_span
        upper = float(center) + half_span
        return max(-max_float, lower), min(max_float, upper)

    if dimensions == 2:
        half_span = padded_half_span(float(half_ranges.max()))
        axis.set_xlim(*finite_limits(centers[0], half_span))
        axis.set_ylim(*finite_limits(centers[1], half_span))
        axis.set_aspect("equal", adjustable="box")
    else:
        half_spans = [padded_half_span(float(value)) for value in half_ranges]
        for setter, center, half_span in zip(
            (axis.set_xlim, axis.set_ylim, axis.set_zlim), centers, half_spans
        ):
            setter(*finite_limits(center, half_span))
        axis.set_box_aspect(half_ranges / half_ranges.max())


def render_flight_preview(
    trajectory_path: Path,
    output_path: Path,
    step: int,
    predator_path: Path | None = None,
    *,
    width: int = 960,
    height: int = 640,
    dpi: int = 100,
) -> Path:
    """Render one flight trajectory step to a PNG without Blender."""
    if (
        isinstance(step, (bool, np.bool_))
        or not isinstance(step, (int, np.integer))
        or step < 0
    ):
        raise ValueError("step must be a non-negative integer")
    for name, value in (("width", width), ("height", height), ("dpi", dpi)):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer")

    trajectory_path = Path(trajectory_path)
    output_path = Path(output_path)
    source_paths = [trajectory_path]
    if predator_path is not None:
        source_paths.append(Path(predator_path))
    for source_path in source_paths:
        same_path = output_path.resolve() == source_path.resolve()
        if not same_path and output_path.exists() and source_path.exists():
            try:
                same_path = os.path.samefile(output_path, source_path)
            except OSError:
                same_path = False
        if same_path:
            raise ValueError(
                f"preview output must not overwrite an input trajectory: {source_path}"
            )
    if output_path.suffix and output_path.suffix.lower() != ".png":
        raise ValueError("preview output path must use a .png suffix")

    data: TrajectoryData = load_trajectory(trajectory_path, assume_species="fly")
    if step not in data.frames:
        raise ValueError(f"trajectory has no sample at step {step}")

    samples = data.frames[step]
    agent_ids = sorted(samples)
    positions = np.asarray([samples[agent_id][0] for agent_id in agent_ids])
    all_positions = [positions]
    predator = (
        _predator_position(
            predator_path, step, data.dimensions, expected_time=data.times[step]
        )
        if predator_path is not None
        else None
    )
    if predator is not None:
        all_positions.append(predator[None, :])
    bounds_positions = np.concatenate(all_positions, axis=0)
    coordinate_scale = 1.0
    max_coordinate = float(np.max(np.abs(bounds_positions)))
    if max_coordinate > 1e150:
        coordinate_scale = 10.0 ** math.floor(math.log10(max_coordinate))
        positions = positions / coordinate_scale
        bounds_positions = bounds_positions / coordinate_scale
        if predator is not None:
            predator = predator / coordinate_scale

    figure = Figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111, projection="3d" if data.dimensions == 3 else None)
    species = data.species_by_agent
    for name in sorted({species[agent_id] for agent_id in agent_ids}):
        selected = [
            index for index, agent_id in enumerate(agent_ids)
            if species[agent_id] == name
        ]
        coordinates = positions[selected]
        color = _SPECIES_COLORS.get(name, "#777777")
        if data.dimensions == 3:
            axis.scatter(
                coordinates[:, 0], coordinates[:, 1], coordinates[:, 2],
                s=18, color=color, label=name,
            )
        else:
            axis.scatter(
                coordinates[:, 0], coordinates[:, 1],
                s=24, color=color, label=name,
            )
    if predator is not None:
        if data.dimensions == 3:
            axis.scatter(
                [predator[0]], [predator[1]], [predator[2]],
                s=90, marker="X", color="#d62728", label="predator",
            )
        else:
            axis.scatter(
                [predator[0]], [predator[1]],
                s=90, marker="X", color="#d62728", label="predator",
            )

    time = data.times[step]
    axis.set_title(f"Flight preview — step {step}, t={time:.4g}")
    coordinate_suffix = (
        f" / {coordinate_scale:.0e}" if coordinate_scale != 1.0 else ""
    )
    axis.set_xlabel(f"x{coordinate_suffix}")
    axis.set_ylabel(f"y{coordinate_suffix}")
    if data.dimensions == 3:
        axis.set_zlabel(f"z{coordinate_suffix}")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best")
    _set_spatial_bounds(axis, bounds_positions, data.dimensions)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=f".{output_path.stem}.",
            suffix=".png",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        figure.savefig(temporary_path, format="png", dpi=dpi)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        figure.clear()
    return output_path
