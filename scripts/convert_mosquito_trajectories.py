#!/usr/bin/env python
"""Convert the Photonic Fence mosquito tracking CSV to our CSV schema.

Source: "Original Data of Predicting Mosquito Flight Behavior Using Bayesian
Dynamical Systems Learning" (Zenodo record 15277051, file
``1-31-25-Anopheles.csv``).  Columns are ``id, datetime, x_cm, y_cm, z_cm,
speed_mps, acceleration_mps2, distance_cm``; positions are in centimetres,
datetimes are ISO-like strings, and each ``id`` is one tracked mosquito.

Each ``id`` is a single mosquito, but different mosquitoes share
datetimes, so global steps are assigned from the sorted unique datetimes.
Velocities are derived from successive positions of the same agent (the
source provides per-sample speed but not per-axis velocity).

Example:
    python scripts/convert_mosquito_trajectories.py \\
        --input results/external-mosquito/1-31-25-Anopheles.csv \\
        --output results/external-mosquito/converted_mosquito.csv

To keep only agents with uniform 10 ms sampling:
    python scripts/convert_mosquito_trajectories.py \\
        --input results/external-mosquito/1-31-25-Anopheles.csv \\
        --output results/external-mosquito/converted_mosquito_regular.csv \\
        --regular-dt 0.01
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from collections import defaultdict
from datetime import datetime
from numbers import Real
from pathlib import Path
from typing import Callable, TextIO

import numpy as np

SOURCE_URL = "https://zenodo.org/records/15277051"

REQUIRED_COLUMNS = {"id", "datetime", "x_cm", "y_cm", "z_cm"}


def _atomic_write(path: Path, write_content: Callable[[TextIO], None]) -> None:
    """Write a complete UTF-8 file before replacing its destination."""
    temporary_path = _stage_output(path, write_content)
    try:
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _stage_output(path: Path, write_content: Callable[[TextIO], None]) -> Path:
    """Write a complete UTF-8 sibling file without publishing it yet."""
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
            write_content(handle)
            handle.flush()
            os.fsync(handle.fileno())
        return temporary_path
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def _sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for source provenance."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_source(path: Path) -> list[tuple[datetime, int, np.ndarray]]:
    """Parse the source CSV into (time, agent_id, position-in-metres) rows."""
    records: list[tuple[datetime, int, np.ndarray]] = []
    agent_ids: dict[str, int] = {}
    seen_samples: set[tuple[str, datetime]] = set()
    timezone_aware: bool | None = None
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        raw_fieldnames = reader.fieldnames or []
        if not raw_fieldnames or any(
            not name or not name.strip() for name in raw_fieldnames
        ):
            raise ValueError(f"{path.name}: source header contains an empty column name")
        fieldnames = [name.strip() for name in raw_fieldnames]
        duplicates = sorted(name for name, count in Counter(fieldnames).items() if count > 1)
        if duplicates:
            raise ValueError(
                f"{path.name}: source header contains duplicate columns: {duplicates}"
            )
        reader.fieldnames = fieldnames
        if not REQUIRED_COLUMNS.issubset(fieldnames):
            raise ValueError(
                f"{path.name}: expected columns {sorted(REQUIRED_COLUMNS)}, "
                f"got {sorted(fieldnames)}"
        )
        for row_number, row in enumerate(reader, start=2):
            if row.get(None) is None and all(
                value is None or not value.strip() for value in row.values()
            ):
                continue
            if None in row or any(value is None for value in row.values()):
                raise ValueError(
                    f"{path.name}: row {row_number} has a different number of values "
                    "than the header"
                )
            key = (row["id"] or "").strip()
            if not key:
                raise ValueError(f"{path.name}: row {row_number} has an empty id")
            try:
                when = datetime.fromisoformat((row["datetime"] or "").strip())
            except ValueError as error:
                raise ValueError(
                    f"{path.name}: row {row_number} has invalid datetime "
                    f"{row.get('datetime')!r}"
                ) from error
            row_timezone_aware = when.utcoffset() is not None
            if timezone_aware is not None and row_timezone_aware != timezone_aware:
                raise ValueError(
                    f"{path.name}: row {row_number} mixes timezone-aware and "
                    "timezone-naive datetimes"
                )
            timezone_aware = row_timezone_aware
            sample_key = (key, when)
            if sample_key in seen_samples:
                raise ValueError(
                    f"{path.name}: row {row_number} duplicates id {key!r} "
                    f"at {when.isoformat()}"
                )
            seen_samples.add(sample_key)
            if key not in agent_ids:
                agent_ids[key] = len(agent_ids)
            coordinates = []
            for column in ("x_cm", "y_cm", "z_cm"):
                try:
                    value = float(row[column])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"{path.name}: row {row_number} has invalid {column} "
                        f"{row.get(column)!r}"
                    ) from error
                if not math.isfinite(value):
                    raise ValueError(
                        f"{path.name}: row {row_number} has non-finite {column} "
                        f"{row.get(column)!r}"
                    )
                coordinates.append(value / 100.0)
            position = np.array(coordinates)
            records.append((when, agent_ids[key], position))
    stable_id = {
        assigned_id: index
        for index, (_source_key, assigned_id) in enumerate(sorted(agent_ids.items()))
    }
    return [
        (when, stable_id[agent_id], position)
        for when, agent_id, position in records
    ]


def convert_source(
    path: Path,
    output: Path,
    species: str = "mosquito",
    regular_dt: float | None = None,
) -> dict:
    """Convert the source CSV to the calibration schema; return provenance.

    When ``regular_dt`` is given, only agents whose consecutive sample
    intervals are all equal to ``regular_dt`` (seconds) are kept.
    """
    path = Path(path)
    output = Path(output)
    if path.resolve() == output.resolve():
        raise ValueError("input and output paths must be different")
    metadata_path = output.with_suffix(".metadata.json")
    if path.resolve() == metadata_path.resolve():
        raise ValueError("metadata output path must be different from input")
    incomplete_marker = output.with_name(f".{output.name}.conversion-incomplete")
    if incomplete_marker.exists():
        raise RuntimeError(
            f"incomplete mosquito conversion detected: {incomplete_marker}; "
            "inspect or restore the CSV and metadata before removing the marker"
        )
    if not isinstance(species, str) or not species.strip():
        raise ValueError("species must be a non-empty string")
    species = species.strip()
    if regular_dt is not None and (
        isinstance(regular_dt, bool)
        or not isinstance(regular_dt, Real)
        or not math.isfinite(regular_dt)
        or regular_dt <= 0
    ):
        raise ValueError("regular_dt must be a finite positive number")
    source_sha256 = _sha256_file(path)
    records = parse_source(path)
    if not records:
        raise ValueError(f"{path.name}: no rows")

    base_time = min(record[0] for record in records)
    unique_times = sorted({record[0] for record in records})
    step_of = {when: index for index, when in enumerate(unique_times)}

    per_agent: dict[int, list[tuple[datetime, np.ndarray]]] = defaultdict(list)
    for when, agent_id, position in records:
        per_agent[agent_id].append((when, position))

    if regular_dt is not None:
        interval_tolerance = min(1e-6, regular_dt * 1e-4)
        filtered: dict[int, list[tuple[datetime, np.ndarray]]] = {}
        for agent_id, items in per_agent.items():
            items = sorted(items, key=lambda item: item[0])
            if all(
                abs(
                    (items[index + 1][0] - items[index][0]).total_seconds()
                    - regular_dt
                )
                < interval_tolerance
                for index in range(len(items) - 1)
            ) and len(items) >= 2:
                filtered[agent_id] = items
        per_agent = filtered
        if not per_agent:
            raise ValueError(
                f"no agents have at least two consecutive samples at {regular_dt:g} s"
            )

    # Derive per-sample velocities from successive positions of the same
    # agent.  The last sample of each agent has no successor and keeps a
    # zero velocity.
    velocity_of: dict[tuple[int, int], np.ndarray] = {}
    for agent_id, items in sorted(per_agent.items()):
        items.sort(key=lambda item: item[0])
        for index in range(len(items) - 1):
            span = (items[index + 1][0] - items[index][0]).total_seconds()
            if span > 0:
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    delta = (items[index + 1][1] - items[index][1]) / span
                if not np.all(np.isfinite(delta)):
                    raise ValueError(
                        f"agent {agent_id} has non-finite derived velocity "
                        f"at {items[index][0].isoformat()}"
                    )
            else:
                delta = np.zeros(items[0][1].shape)
            velocity_of[(agent_id, index)] = delta

    rows_written = sum(len(items) for items in per_agent.values())

    def write_trajectory(handle: TextIO) -> None:
        writer = csv.writer(handle)
        writer.writerow(
            ["step", "time", "agent_id", "species", "x", "y", "z", "v_x", "v_y", "v_z"]
        )
        for agent_id, items in sorted(per_agent.items()):
            items.sort(key=lambda item: item[0])
            for index, (when, position) in enumerate(items):
                velocity = velocity_of.get((agent_id, index), np.zeros(3))
                writer.writerow(
                    [
                        step_of[when],
                        (when - base_time).total_seconds(),
                        agent_id,
                        species,
                        float(position[0]),
                        float(position[1]),
                        float(position[2]),
                        float(velocity[0]),
                        float(velocity[1]),
                        float(velocity[2]),
                    ]
                )

    provenance = {
        "source_repository": SOURCE_URL,
        "units": {"position": "m", "velocity": "m/s", "time": "s"},
        "species": species,
        "rows_written": rows_written,
        "agents_written": len(per_agent),
        "regular_dt_seconds": regular_dt,
        "source_file": path.name,
        "source_sha256": source_sha256,
    }
    def write_metadata(handle: TextIO) -> None:
        handle.write(json.dumps(provenance, indent=2) + "\n")

    temporary_paths: list[Path] = []
    try:
        temporary_paths.append(_stage_output(output, write_trajectory))
        temporary_paths.append(_stage_output(metadata_path, write_metadata))
        try:
            with incomplete_marker.open("x", encoding="utf-8") as handle:
                handle.write(
                    "Mosquito conversion publication is incomplete. Inspect or "
                    "restore the converted CSV and metadata before removing "
                    "this marker.\n"
                )
        except FileExistsError as error:
            raise RuntimeError(
                f"incomplete mosquito conversion detected: {incomplete_marker}; "
                "inspect or restore the CSV and metadata before removing the marker"
            ) from error
        os.replace(temporary_paths[0], output)
        os.replace(temporary_paths[1], metadata_path)
        incomplete_marker.unlink()
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)
    return provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--species", default="mosquito")
    parser.add_argument(
        "--regular-dt",
        type=float,
        default=None,
        help="keep only agents whose consecutive sample intervals are all equal to this value (seconds)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    provenance = convert_source(
        args.input,
        args.output,
        species=args.species,
        regular_dt=args.regular_dt,
    )
    print(
        f"converted {provenance['rows_written']} rows from {args.input} "
        f"({provenance['agents_written']} agents)"
    )
    if args.regular_dt is not None:
        print(f"regular sample interval: {args.regular_dt:g} s")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
