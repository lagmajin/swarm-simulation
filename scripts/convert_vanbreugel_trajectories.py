#!/usr/bin/env python
"""Convert Van Breugel-lab example Drosophila trajectories to our CSV schema.

Source: example trajectories in
https://github.com/vanbreugel-lab/drosophila_body_orientation_predictor
(columns x,y,z in metres; xvel,yvel,zvel in m/s; time in s; frame index),
themselves extracted from the SplitFlowOptoTracking datasets (free-flight
Drosophila melanogaster in laminar/varwind airflow; see that repository).

Each source file is one single-fly flight snippet.  Files are converted to
distinct agent ids with non-overlapping global step ranges, so calibration
statistics aggregate speed/turn-rate over snippets without inventing
simultaneous multi-fly frames (nearest-neighbour distances are therefore
not estimable from this data).

Example:
    python scripts/convert_vanbreugel_trajectories.py \
        --input-dir results/external-vanbreugel \
        --output results/external-vanbreugel/converted_fly.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

SOURCE_URL = (
    "https://github.com/vanbreugel-lab/drosophila_body_orientation_predictor"
)
STEP_GAP = 1000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_source(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"x", "y", "z", "xvel", "yvel", "zvel", "time", "frame"}
        raw_fieldnames = reader.fieldnames or []
        if not raw_fieldnames or any(
            not name or not name.strip() for name in raw_fieldnames
        ):
            raise ValueError(f"{path.name}: source header contains an empty column name")
        fieldnames = [name.strip() for name in raw_fieldnames]
        duplicates = sorted(
            {name for name in fieldnames if fieldnames.count(name) > 1}
        )
        if duplicates:
            raise ValueError(
                f"{path.name}: source header contains duplicate columns {duplicates}"
            )
        reader.fieldnames = fieldnames
        if not fieldnames or not required.issubset(fieldnames):
            raise ValueError(
                f"{path.name}: expected columns {sorted(required)}, "
                f"got {sorted(fieldnames)}"
            )
        records: list[dict[str, float]] = []
        columns = {
            "x": "x",
            "y": "y",
            "z": "z",
            "v_x": "xvel",
            "v_y": "yvel",
            "v_z": "zvel",
            "time": "time",
        }
        seen_frames: set[int] = set()
        previous_frame: int | None = None
        previous_time: float | None = None
        for row_number, row in enumerate(reader, start=2):
            if row.get(None) is None and all(
                value is None or not value.strip() for value in row.values()
            ):
                continue
            if None in row or any(value is None for value in row.values()):
                raise ValueError(
                    f"{path.name}: row {row_number} has a different number of "
                    "fields than the source header"
                )
            record: dict[str, float] = {}
            for output_name, source_name in columns.items():
                try:
                    value = float(row[source_name])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"{path.name}: row {row_number} has invalid "
                        f"{source_name} {row.get(source_name)!r}"
                    ) from error
                if not np.isfinite(value):
                    raise ValueError(
                        f"{path.name}: row {row_number} has non-finite "
                        f"{source_name} {row.get(source_name)!r}"
                    )
                record[output_name] = value
            try:
                frame_value = Decimal(row["frame"])
            except (InvalidOperation, TypeError, ValueError) as error:
                raise ValueError(
                    f"{path.name}: row {row_number} has invalid frame "
                    f"{row.get('frame')!r}"
                ) from error
            if not frame_value.is_finite() or frame_value != frame_value.to_integral_value():
                raise ValueError(
                    f"{path.name}: row {row_number} has non-integer frame "
                    f"{row.get('frame')!r}"
                )
            if frame_value < 0:
                raise ValueError(
                    f"{path.name}: row {row_number} has negative frame "
                    f"{row.get('frame')!r}"
                )
            frame = int(frame_value)
            if frame in seen_frames:
                raise ValueError(
                    f"{path.name}: row {row_number} duplicates frame {frame}"
                )
            if previous_frame is not None and frame < previous_frame:
                raise ValueError(
                    f"{path.name}: row {row_number} has frame {frame} out of order "
                    f"after frame {previous_frame}"
                )
            if previous_time is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    elapsed = record["time"] - previous_time
                if not np.isfinite(elapsed):
                    raise ValueError(
                        f"{path.name}: row {row_number} time interval after "
                        f"{previous_time} must be finite"
                    )
                if elapsed <= 0:
                    raise ValueError(
                        f"{path.name}: row {row_number} has time {record['time']} "
                        f"that does not increase after {previous_time}"
                    )
            seen_frames.add(frame)
            previous_frame = frame
            previous_time = record["time"]
            record["frame"] = frame
            records.append(record)
        return records


def convert_files(paths: list[Path], output: Path, species: str = "fly") -> dict:
    """Convert source files to the calibration schema; return provenance."""
    if not isinstance(species, str) or not species.strip():
        raise ValueError("species must be a non-empty string")
    species = species.strip()
    output = Path(output)
    resolved_output = output.resolve()
    metadata_path = output.with_suffix(".metadata.json")
    resolved_metadata = metadata_path.resolve()
    if any(Path(path).resolve() == resolved_output for path in paths):
        raise ValueError("output path must be different from every source CSV")
    if any(Path(path).resolve() == resolved_metadata for path in paths):
        raise ValueError("metadata output path must be different from every source CSV")
    incomplete_marker = output.with_name(f".{output.name}.conversion-incomplete")
    if incomplete_marker.exists():
        raise RuntimeError(
            f"incomplete trajectory conversion detected: {incomplete_marker}; "
            "inspect or restore the CSV and metadata before removing the marker"
        )
    source_files = [(Path(path), read_source(Path(path))) for path in paths]
    if not source_files or not any(source_rows for _path, source_rows in source_files):
        raise ValueError("at least one source trajectory row is required")
    output.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    step_offset = 0
    last_global_time: float | None = None
    file_info: list[dict[str, object]] = []
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(
                ["step", "time", "agent_id", "species", "x", "y", "z", "v_x", "v_y", "v_z"]
            )
            for agent_id, (path, source_rows) in enumerate(source_files):
                if not source_rows:
                    continue
                frames = [int(row["frame"]) for row in source_rows]
                times = np.array([row["time"] for row in source_rows], dtype=float)
                diffs = np.diff(times)
                positive = diffs[diffs > 0]
                dt = float(np.median(positive)) if len(positive) else 0.01
                first_frame = min(frames)
                local_steps = [frame - first_frame for frame in frames]
                time_offset = step_offset * dt
                base_time = float(times[np.argmin(frames)])
                if last_global_time is not None:
                    time_offset = max(time_offset, last_global_time + dt)
                for row, local_step in zip(source_rows, local_steps):
                    global_time = (row["time"] - base_time) + time_offset
                    writer.writerow(
                        [
                            int(local_step + step_offset),
                            global_time,
                            agent_id,
                            species,
                            row["x"],
                            row["y"],
                            row["z"],
                            row["v_x"],
                            row["v_y"],
                            row["v_z"],
                        ]
                    )
                    rows_written += 1
                    last_global_time = global_time
                file_info.append(
                    {
                        "file": path.name,
                        "sha256": sha256_file(path),
                        "agent_id": agent_id,
                        "rows": len(source_rows),
                        "dt": dt,
                        "global_step_start": int(step_offset),
                        "global_step_end": int(step_offset + max(local_steps)),
                    }
                )
                step_offset += max(local_steps) + STEP_GAP
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    provenance = {
        "source_repository": SOURCE_URL,
        "units": {"position": "m", "velocity": "m/s", "time": "s"},
        "species": species,
        "files": file_info,
        "rows_written": rows_written,
    }
    metadata_temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=metadata_path.parent,
            prefix=f".{metadata_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            metadata_temporary = Path(handle.name)
            handle.write(json.dumps(provenance, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        with incomplete_marker.open("x", encoding="utf-8") as handle:
            handle.write(
                "Trajectory conversion publication is incomplete. Inspect or "
                "restore the converted CSV and metadata before removing this "
                "marker.\n"
            )
        os.replace(temporary_path, output)
        temporary_path = None
        os.replace(metadata_temporary, metadata_path)
        metadata_temporary = None
        incomplete_marker.unlink()
    except FileExistsError as error:
        if incomplete_marker.exists():
            raise RuntimeError(
                f"incomplete trajectory conversion detected: {incomplete_marker}; "
                "inspect or restore the CSV and metadata before removing the marker"
            ) from error
        raise
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        if metadata_temporary is not None:
            metadata_temporary.unlink(missing_ok=True)
    return provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--species", default="fly")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(args.input_dir.glob("*.csv"))
    paths = [p for p in paths if not p.name.startswith("converted")]
    if not paths:
        raise SystemExit(f"no source CSV files in {args.input_dir}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    provenance = convert_files(paths, args.output, species=args.species)
    print(f"converted {provenance['rows_written']} rows from {len(paths)} files")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
