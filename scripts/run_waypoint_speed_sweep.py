#!/usr/bin/env python
"""Sweep waypoint angular speed for leader-following swarms.

The waypoint orbits at radius ``leader_waypoint_radius_fraction`` of the
world.  Its linear speed is radius * angular speed; at the previous setting
(0.2 rad/s, radius 12.5) that is 2.5 units/s, above both species' maximum
speeds, and follower waypoint-velocity alignment was negative.  This sweep
tests whether slower waypoints restore positive alignment.

Example:
    python scripts/run_waypoint_speed_sweep.py --steps 300 --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
from dataclasses import asdict, replace
from pathlib import Path
import tempfile

import numpy as np

from swarm_sim.cli_config import load_experiment_params
from swarm_sim.flight import FlightParams, FlightSimulation, mean_spatial_spread

ROOT = Path(__file__).resolve().parents[1]
ANGULAR_SPEEDS = (0.05, 0.1, 0.2)


def _stage_text(path: Path, text: str) -> Path:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=path.suffix or ".tmp",
            encoding="utf-8",
            newline="",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
        return temporary_path
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "experiments" / "flying_3d_leader_velocity.json",
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--n", type=int)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "waypoint-speed-sweep"
    )
    return parser.parse_args()


def mean_leader_waypoint_error(
    positions: np.ndarray,
    leader_mask: np.ndarray,
    waypoint: np.ndarray,
    params: FlightParams,
) -> float:
    """Measure leader-to-waypoint distance in the simulation's boundary space."""
    if not np.any(leader_mask):
        return float("nan")
    delta = positions[leader_mask] - waypoint
    if params.boundary == "wrap":
        size = np.asarray(params.world_size, dtype=float)
        delta = (delta + size / 2.0) % size - size / 2.0
    distances = np.hypot.reduce(np.abs(delta), axis=1)
    return float(distances.mean())


def run_condition(params: FlightParams, seed: int, steps: int) -> dict[str, float]:
    sim = FlightSimulation(params, seed=seed)
    history = [sim.metrics()]
    leader_errors: list[tuple[int, float]] = []
    spreads: list[float] = []
    for step in range(1, steps + 1):
        sim.step()
        history.append(sim.metrics())
        if sim.leader_mask.any():
            leader_errors.append(
                (
                    step,
                    mean_leader_waypoint_error(
                        sim.positions,
                        sim.leader_mask,
                        sim._leader_waypoint(),
                        params,
                    ),
                )
            )
        spreads.append(mean_spatial_spread(sim.positions, params))
    tail_start_step = max(0, len(history) // 2)
    tail = history[tail_start_step:]
    tail_errors = [error for step, error in leader_errors if step >= tail_start_step]
    tail_spreads = spreads[max(0, tail_start_step - 1):]

    def tail_mean(key: str) -> float:
        values = [row[key] for row in tail if np.isfinite(row[key])]
        return float(np.mean(values)) if values else float("nan")

    summary = {
        "follower_waypoint_alignment_tail": tail_mean(
            "follower_waypoint_velocity_alignment"
        ),
        "follower_leader_alignment_tail": tail_mean(
            "follower_leader_velocity_alignment"
        ),
        "polarization_tail": tail_mean("polarization"),
        "leader_reach_tail": tail_mean("leader_reach_fraction"),
        "mean_speed_tail": tail_mean("mean_speed"),
        "leader_waypoint_error_tail": (
            float(np.mean(tail_errors)) if tail_errors else float("nan")
        ),
        "spread_tail": float(np.mean(tail_spreads)) if tail_spreads else float("nan"),
    }
    for key in (
        "follower_waypoint_velocity_alignment",
        "follower_leader_velocity_alignment",
        "polarization",
        "leader_reach_fraction",
        "mean_speed",
    ):
        summary[f"{key}_tail_valid_samples"] = float(
            sum(np.isfinite(row[key]) for row in tail)
        )
    summary["leader_waypoint_error_tail_valid_samples"] = float(
        sum(np.isfinite(value) for value in tail_errors)
    )
    summary["spread_tail_valid_samples"] = float(
        sum(np.isfinite(value) for value in tail_spreads)
    )
    return summary


def main() -> None:
    args = parse_args()
    seed_texts = [value.strip() for value in args.seeds.split(",")]
    if not seed_texts or any(
        not value or re.fullmatch(r"[0-9]+", value) is None for value in seed_texts
    ):
        raise SystemExit(
            "--seeds must be a comma-separated list of non-negative integers"
        )
    seeds = [int(value) for value in seed_texts]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("--seeds must not contain duplicates")
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")
    if args.n is not None and args.n <= 0:
        raise SystemExit("--n must be positive")
    base = load_experiment_params(args.config, FlightParams, "flight")
    if args.n is not None:
        base = replace(base, n=args.n)
    args.output.mkdir(parents=True, exist_ok=True)
    incomplete_marker = args.output / ".waypoint-speed-output-incomplete"
    if incomplete_marker.exists():
        raise RuntimeError(
            "incomplete waypoint-speed output publication detected: "
            f"{incomplete_marker}; inspect or restore the output files before "
            "removing the marker"
        )
    world_min = min(base.world_size[0], base.world_size[1])
    orbit_radius = base.leader_waypoint_radius_fraction * world_min

    records: list[dict[str, object]] = []
    for angular_speed in ANGULAR_SPEEDS:
        params = replace(base, leader_waypoint_speed=angular_speed)
        for seed in seeds:
            summary = run_condition(params, seed=seed, steps=args.steps)
            record = {
                "angular_speed": angular_speed,
                "waypoint_linear_speed": orbit_radius * angular_speed,
                "seed": seed,
                **summary,
            }
            records.append(record)
            print(f"omega={angular_speed} seed={seed}", summary)

    metadata = {
        "base_params": asdict(base),
        "steps": args.steps,
        "seeds": seeds,
        "angular_speeds": ANGULAR_SPEEDS,
        "orbit_radius": orbit_radius,
        "species_max_speeds_note": "fly 2.4 / mosquito 1.1 in swarm_sim.species",
    }
    metadata_text = json.dumps(metadata, indent=2) + "\n"
    summary_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(summary_buffer, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    destinations = (
        (args.output / "metadata.json", metadata_text),
        (args.output / "summary.csv", summary_buffer.getvalue()),
    )
    temporary_paths: list[Path] = []
    try:
        for destination, text in destinations:
            temporary_paths.append(_stage_text(destination, text))
        try:
            with incomplete_marker.open("x", encoding="utf-8") as handle:
                handle.write(
                    "Waypoint-speed output publication is incomplete. Inspect "
                    "or restore metadata.json and summary.csv before removing "
                    "this marker.\n"
                )
        except FileExistsError as error:
            raise RuntimeError(
                "incomplete waypoint-speed output publication detected: "
                f"{incomplete_marker}; inspect or restore the output files "
                "before removing the marker"
            ) from error
        for temporary_path, (destination, _text) in zip(
            temporary_paths, destinations
        ):
            os.replace(temporary_path, destination)
        incomplete_marker.unlink()
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)
    print(f"saved waypoint-speed sweep to {args.output}")


if __name__ == "__main__":
    main()
