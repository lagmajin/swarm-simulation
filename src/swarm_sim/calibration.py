"""Estimate per-species flight statistics from a trajectory CSV.

Input schema (one row per agent per recorded step)::

    step, time, agent_id, species, x, y[, z], v_x, v_y[, v_z]

``species`` may be omitted if ``assume_species`` is given.  Velocity columns
may be omitted, in which case velocities are derived from successive
positions.  Positions are assumed to be unwrapped (no torus jumps); wrap
handling for nearest-neighbour distances is optional.

The estimators are deliberately simple descriptive statistics.  They do not
fit a model, and turn rates derived from noisy positions will be inflated
unless the source tracking is smoothed upstream.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from swarm_sim.flight import pairwise_deltas
from swarm_sim.species import PROFILES

Frame = dict[int, tuple[np.ndarray, np.ndarray]]  # agent_id -> (position, velocity)


def _stable_norm(values: np.ndarray, axis: int = -1) -> np.ndarray | np.float64:
    """Compute Euclidean norms without squaring large finite components."""
    with np.errstate(over="ignore"):
        return np.hypot.reduce(np.abs(values), axis=axis)


def _unit_direction(values: np.ndarray) -> np.ndarray:
    """Normalize a vector without overflowing its Euclidean norm."""
    scale = float(np.max(np.abs(values)))
    if scale == 0.0:
        return np.zeros_like(values)
    scaled = values / scale
    return scaled / _stable_norm(scaled)


def _parse_finite_float(row: dict[str, str], field_name: str, row_number: int) -> float:
    """Parse a required numeric CSV field with a row-aware error."""
    try:
        value = float(row[field_name])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"row {row_number} has invalid numeric {field_name} {row.get(field_name)!r}"
        ) from error
    if not np.isfinite(value):
        raise ValueError(
            f"row {row_number} has non-finite numeric {field_name} {row.get(field_name)!r}"
        )
    return value


def _iter_decoded_rows(
    reader: csv.DictReader, path: Path
) -> Iterable[dict[str, str]]:
    try:
        yield from reader
    except UnicodeDecodeError as error:
        raise ValueError(f"trajectory {path} is not valid UTF-8") from error


@dataclass
class TrajectoryData:
    dimensions: int
    frames: dict[int, Frame]
    times: dict[int, float]
    species_by_agent: dict[int, str]
    velocity_derived: bool = False
    _dt: float | None = field(default=None, repr=False)

    @property
    def steps(self) -> list[int]:
        return sorted(self.frames)

    @property
    def dt(self) -> float | None:
        if self._dt is not None:
            return self._dt
        ordered = [self.times[step] for step in self.steps]
        diffs = np.diff(ordered)
        diffs = diffs[diffs > 0]
        return float(np.median(diffs)) if len(diffs) else None


def load_trajectory(path: Path, assume_species: str | None = None) -> TrajectoryData:
    """Load a trajectory CSV in the schema described in the module docstring."""
    path = Path(path)
    if assume_species is not None:
        if not isinstance(assume_species, str):
            raise ValueError("assume_species must be a non-empty string")
        assume_species = assume_species.strip()
        if not assume_species:
            raise ValueError("assume_species must be a non-empty string")
    frames: dict[int, Frame] = defaultdict(dict)
    times: dict[int, float] = {}
    species_by_agent: dict[int, str] = {}
    try:
        handle = path.open(newline="", encoding="utf-8-sig")
    except OSError as error:
        raise ValueError(f"cannot read trajectory {path}: {error}") from error
    with handle:
        reader = csv.DictReader(handle)
        try:
            fieldnames = reader.fieldnames or []
        except UnicodeDecodeError as error:
            raise ValueError(f"trajectory {path} is not valid UTF-8") from error
        if not fieldnames or any(not name or not name.strip() for name in fieldnames):
            raise ValueError("trajectory header contains an empty column name")
        fieldnames = [name.strip() for name in fieldnames]
        reader.fieldnames = fieldnames
        duplicates = sorted(
            name for name, count in Counter(fieldnames).items() if count > 1
        )
        if duplicates:
            raise ValueError(f"trajectory header contains duplicate columns: {duplicates}")
        fields = set(fieldnames)
        base_required = {"step", "time", "agent_id", "x", "y"}
        if not base_required.issubset(fields):
            raise ValueError(f"trajectory must contain columns: {sorted(base_required)}")
        has_z = "z" in fields
        velocity_fields = {"v_x", "v_y", "v_z"} & fields
        expected_velocity_fields = {"v_x", "v_y", "v_z"} if has_z else {"v_x", "v_y"}
        if velocity_fields and not expected_velocity_fields.issubset(fields):
            missing = sorted(expected_velocity_fields - fields)
            raise ValueError(f"{'3D' if has_z else '2D'} trajectories with velocity columns must contain: {missing}")
        has_velocity = bool(velocity_fields)
        dimensions = 3 if has_z else 2
        if "species" not in fields and assume_species is None:
            raise ValueError("trajectory has no 'species' column; pass assume_species")
        for row_number, row in enumerate(_iter_decoded_rows(reader, path), start=2):
            if row.get(None) is None and all(
                value is None or not value.strip() for value in row.values()
            ):
                continue
            if None in row or any(value is None for value in row.values()):
                raise ValueError(
                    f"row {row_number} has a different number of values than the header"
                )
            try:
                step = int(row["step"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"row {row_number} has invalid integer step {row.get('step')!r}"
                ) from error
            try:
                agent_id = int(row["agent_id"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"row {row_number} has invalid integer agent_id "
                    f"{row.get('agent_id')!r}"
                ) from error
            if step < 0:
                raise ValueError(f"row {row_number} has negative step {step}")
            if agent_id < 0:
                raise ValueError(f"row {row_number} has negative agent_id {agent_id}")
            species = (row.get("species") or "").strip() if "species" in fields else ""
            if not species:
                if assume_species is None:
                    raise ValueError(
                        f"row {row_number} has an empty species; pass assume_species"
                    )
                species = assume_species
            if agent_id in species_by_agent and species_by_agent[agent_id] != species:
                raise ValueError(
                    f"agent {agent_id} has inconsistent species at step {step}: "
                    f"{species_by_agent[agent_id]!r} and {species!r}"
                )
            species_by_agent.setdefault(agent_id, species)
            time = _parse_finite_float(row, "time", row_number)
            if step in times and not np.isclose(times[step], time, rtol=0.0, atol=1e-9):
                raise ValueError(
                    f"step {step} has inconsistent times: {times[step]} and {time}"
                )
            position = np.array(
                [_parse_finite_float(row, "x", row_number),
                 _parse_finite_float(row, "y", row_number)]
                + ([_parse_finite_float(row, "z", row_number)] if has_z else [])
            )
            if has_velocity:
                velocity = np.array(
                    [_parse_finite_float(row, "v_x", row_number),
                     _parse_finite_float(row, "v_y", row_number)]
                    + ([_parse_finite_float(row, "v_z", row_number)] if has_z else [])
                )
            else:
                velocity = np.zeros(dimensions)
            if agent_id in frames[step]:
                raise ValueError(f"duplicate sample for step {step}, agent {agent_id}")
            frames[step][agent_id] = (position, velocity)
            times[step] = time
    if not frames:
        raise ValueError("trajectory contains no rows")
    ordered_steps = sorted(times)
    for previous_step, step in zip(ordered_steps[:-1], ordered_steps[1:]):
        with np.errstate(over="ignore", invalid="ignore"):
            elapsed = times[step] - times[previous_step]
        if not np.isfinite(elapsed):
            raise ValueError(
                f"time interval between step {previous_step} and step {step} "
                "must be finite"
            )
        if elapsed <= 0:
            raise ValueError(
                f"time must increase with step: step {previous_step} at "
                f"{times[previous_step]} followed by step {step} at {times[step]}"
            )
    previous_agent_steps: dict[int, int] = {}
    for step in ordered_steps:
        for agent_id in frames[step]:
            previous_step = previous_agent_steps.get(agent_id)
            if previous_step is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    elapsed = times[step] - times[previous_step]
                if not np.isfinite(elapsed):
                    raise ValueError(
                        f"time interval between samples for agent {agent_id} "
                        f"at steps {previous_step} and {step} must be finite"
                    )
            previous_agent_steps[agent_id] = step
    data = TrajectoryData(
        dimensions=dimensions,
        frames=dict(frames),
        times=times,
        species_by_agent=species_by_agent,
        velocity_derived=not has_velocity,
    )
    if data.velocity_derived:
        _derive_velocities(data)
    return data


def _derive_velocities(data: TrajectoryData) -> None:
    per_agent: dict[int, list[int]] = defaultdict(list)
    for step in data.steps:
        for agent_id in data.frames[step]:
            per_agent[agent_id].append(step)
    for agent_id, steps in per_agent.items():
        steps.sort()
        for index, step in enumerate(steps):
            position = data.frames[step][agent_id][0]
            if index + 1 < len(steps):
                nxt = steps[index + 1]
                span = data.times[nxt] - data.times[step]
                if span > 0:
                    with np.errstate(over="ignore", invalid="ignore"):
                        velocity = (
                            data.frames[nxt][agent_id][0] - position
                        ) / span
                else:
                    velocity = np.zeros(data.dimensions)
            elif index > 0:
                prev = steps[index - 1]
                span = data.times[step] - data.times[prev]
                if span > 0:
                    with np.errstate(over="ignore", invalid="ignore"):
                        velocity = (
                            position - data.frames[prev][agent_id][0]
                        ) / span
                else:
                    velocity = np.zeros(data.dimensions)
            else:
                velocity = data.frames[step][agent_id][1]
            if not np.all(np.isfinite(velocity)):
                raise ValueError(
                    f"cannot derive finite velocity for agent {agent_id} at step {step}"
                )
            data.frames[step][agent_id] = (position, velocity)


def _wrapped_derived_velocities(
    data: TrajectoryData, world_size: tuple[float, ...] | list[float] | np.ndarray
) -> dict[tuple[int, int], np.ndarray]:
    """Derive periodic velocities from shortest frame-to-frame displacements."""
    size = np.asarray(world_size, dtype=float)
    per_agent: dict[int, list[int]] = defaultdict(list)
    for step in data.steps:
        for agent_id in data.frames[step]:
            per_agent[agent_id].append(step)

    velocities: dict[tuple[int, int], np.ndarray] = {}
    for agent_id, steps in per_agent.items():
        steps.sort()
        for index, step in enumerate(steps):
            if index + 1 < len(steps):
                other_step = steps[index + 1]
                start_step, end_step = step, other_step
            elif index > 0:
                other_step = steps[index - 1]
                start_step, end_step = other_step, step
            else:
                continue

            start = data.frames[start_step][agent_id][0]
            end = data.frames[end_step][agent_id][0]
            displacement = pairwise_deltas(
                np.asarray([start, end]), size, wrap=True
            )[0, 1]
            elapsed = data.times[end_step] - data.times[start_step]
            velocities[(step, agent_id)] = displacement / elapsed
    return velocities


def estimate_species_stats(
    data: TrajectoryData,
    max_frames: int = 0,
    max_agents_nn: int = 0,
    wrap: bool = False,
    world_size: tuple[float, ...] | None = None,
) -> dict[str, dict[str, float]]:
    """Estimate speed, turn-rate, acceleration and neighbour statistics.

    ``max_frames`` and ``max_agents_nn`` use zero to mean no subsampling;
    negative values are invalid. When velocities were derived from positions,
    ``wrap=True`` also uses shortest periodic displacements for those velocities.
    """
    for name, value in (
        ("max_frames", max_frames),
        ("max_agents_nn", max_agents_nn),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if not isinstance(wrap, (bool, np.bool_)):
        raise ValueError("wrap must be a boolean")
    if wrap and world_size is None:
        raise ValueError("world_size is required when wrap is enabled")
    if wrap:
        if not isinstance(world_size, (tuple, list, np.ndarray)) or (
            isinstance(world_size, np.ndarray) and world_size.ndim != 1
        ):
            raise ValueError(
                f"world_size must be a one-dimensional sequence with "
                f"{data.dimensions} values"
            )
        if len(world_size) != data.dimensions:
            raise ValueError(
                f"world_size must have {data.dimensions} values for this trajectory"
            )
        if any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(value)
            or value <= 0
            for value in world_size
        ):
            raise ValueError("world_size values must be finite and positive")
    speeds: dict[str, list[float]] = defaultdict(list)
    turn_rates: dict[str, list[float]] = defaultdict(list)
    accelerations: dict[str, list[float]] = defaultdict(list)
    previous: dict[int, tuple[float, np.ndarray]] = {}
    wrapped_velocities = (
        _wrapped_derived_velocities(data, world_size)
        if wrap and data.velocity_derived
        else {}
    )

    for step in data.steps:
        for agent_id, (_position, stored_velocity) in sorted(
            data.frames[step].items()
        ):
            velocity = wrapped_velocities.get(
                (step, agent_id), stored_velocity
            )
            species = data.species_by_agent[agent_id]
            speeds[species].append(float(_stable_norm(velocity)))
            prior = previous.get(agent_id)
            if prior is not None:
                prior_time, prior_velocity = prior
                elapsed = data.times[step] - prior_time
                prior_speed = float(_stable_norm(prior_velocity))
                speed = float(_stable_norm(velocity))
                if elapsed > 0 and prior_speed > 1e-12 and speed > 1e-12:
                    cosine = float(
                        np.dot(
                            _unit_direction(prior_velocity),
                            _unit_direction(velocity),
                        )
                    )
                    angle = float(np.arccos(np.clip(cosine, -1.0, 1.0)))
                    turn_rates[species].append(angle / elapsed)
                if elapsed > 0:
                    accelerations[species].append(
                        float(_stable_norm(velocity - prior_velocity) / elapsed)
                    )
            previous[agent_id] = (data.times[step], velocity)

    nearest_neighbours: dict[str, list[float]] = defaultdict(list)
    neighbour_counts: dict[str, list[float]] = defaultdict(list)
    steps = data.steps
    if max_frames and len(steps) > max_frames:
        if max_frames == 1:
            indices = np.array([(len(steps) - 1) // 2])
        else:
            indices = np.linspace(
                0, len(steps) - 1, max_frames
            ).round().astype(int)
        selected_steps = [steps[int(index)] for index in sorted(set(indices.tolist()))]
    else:
        selected_steps = steps
    size = world_size if world_size is not None else tuple([1.0] * data.dimensions)
    for step in selected_steps:
        frame = data.frames[step]
        agent_ids = sorted(frame)
        if max_agents_nn and len(agent_ids) > max_agents_nn:
            indices = np.linspace(
                0, len(agent_ids) - 1, num=max_agents_nn
            ).round().astype(int)
            agent_ids = [agent_ids[int(index)] for index in indices]
        if len(agent_ids) < 2:
            continue
        positions = np.array([frame[agent_id][0] for agent_id in agent_ids])
        delta = pairwise_deltas(positions, size, wrap)
        distance = _stable_norm(delta, axis=-1)
        np.fill_diagonal(distance, np.inf)
        nearest = distance.min(axis=1)
        for row_index, agent_id in enumerate(agent_ids):
            species = data.species_by_agent[agent_id]
            nearest_neighbours[species].append(float(nearest[row_index]))
            profile = PROFILES.get(species)
            if profile is not None:
                neighbour_counts[species].append(
                    float((distance[row_index] < profile.perception).sum())
                )

    def summarise(values: list[float]) -> dict[str, float]:
        if not values:
            return {"mean": float("nan"), "median": float("nan"), "p95": float("nan"), "n": 0.0}
        array = np.asarray(values)
        scale = float(np.max(np.abs(array)))
        if not np.isfinite(scale):
            ordered = np.sort(array)

            def quantile(fraction: float) -> float:
                position = (len(ordered) - 1) * fraction
                lower = int(np.floor(position))
                upper = int(np.ceil(position))
                if lower == upper:
                    return float(ordered[lower])
                remainder = position - lower
                if not np.isfinite(ordered[upper]):
                    return float(ordered[upper])
                return float(
                    ordered[lower]
                    + (ordered[upper] - ordered[lower]) * remainder
                )

            return {
                "mean": float(array.mean()),
                "median": quantile(0.5),
                "p95": quantile(0.95),
                "n": float(len(array)),
            }
        scaled = array / scale if scale else array
        return {
            "mean": float(scaled.mean() * scale),
            "median": float(np.median(scaled) * scale),
            "p95": float(np.percentile(scaled, 95) * scale),
            "n": float(len(array)),
        }

    stats: dict[str, dict[str, float]] = {}
    for species in sorted(speeds):
        result: dict[str, float] = {}
        for prefix, values in (
            ("speed", speeds[species]),
            ("turn_rate", turn_rates[species]),
            ("acceleration", accelerations[species]),
            ("nearest_neighbor", nearest_neighbours[species]),
            ("neighbors_within_profile_perception", neighbour_counts[species]),
        ):
            for key, value in summarise(values).items():
                result[f"{prefix}_{key}"] = value
        stats[species] = result
    return stats


def compare_to_profiles(stats: dict[str, dict[str, float]]) -> list[dict[str, object]]:
    """Compare estimated statistics against the fly/mosquito hypotheses."""
    rows: list[dict[str, object]] = []
    comparisons = (
        ("speed_p95", "max_speed"),
        ("speed_median", "min_speed"),
        ("turn_rate_p95", "max_turn_rate"),
        ("acceleration_p95", "max_acceleration"),
    )
    for species, values in sorted(stats.items()):
        profile = PROFILES.get(species)
        if profile is None:
            continue
        for estimate_key, profile_field in comparisons:
            estimate = values.get(estimate_key, float("nan"))
            profile_value = float(getattr(profile, profile_field))
            rows.append(
                {
                    "species": species,
                    "metric": estimate_key,
                    "profile_field": profile_field,
                    "profile_value": profile_value,
                    "estimate": estimate,
                    "ratio_estimate_over_profile": estimate / profile_value
                    if np.isfinite(estimate)
                    else float("nan"),
                }
            )
    return rows
