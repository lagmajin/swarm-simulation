#!/usr/bin/env python
"""Fine parameter sweeps around the leader/predator regime transitions.

Leader sweep: leader fraction 0.15-0.30 x perception scale 2-3.
Predator sweep: avoidance weight x radius 14-24.
All conditions share the mixed-species base config; only the swept
parameters differ.  Tail means (second half of each run) are recorded,
including follower velocity-alignment metrics (centroid-to-waypoint
distance is retained only for comparison; it is insensitive for an
orbiting waypoint).

Example:
    python scripts/run_parameter_sweeps.py --steps 300 --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from swarm_sim.cli_config import load_experiment_params
from swarm_sim.flight import FlightParams, FlightSimulation, mean_spatial_spread

ROOT = Path(__file__).resolve().parents[1]
LEADER_FRACTIONS = (0.15, 0.20, 0.25, 0.30)
PERCEPTION_SCALES = (2.0, 2.5, 3.0)
AVOIDANCE_WEIGHTS = (3.0, 6.0)
AVOIDANCE_RADII = (14.0, 18.0, 21.0, 24.0)


def _stage_text(path: Path, text: str) -> Path:
    """Write a complete sibling temporary file ready for publication."""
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
        "--config", type=Path, default=ROOT / "experiments" / "flying_3d_mixed.json"
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--n", type=int)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "parameter-sweeps"
    )
    return parser.parse_args()


def run_sim(params: FlightParams, seed: int, steps: int) -> dict[str, float]:
    sim = FlightSimulation(params, seed=seed)
    history = [sim.metrics()]
    spreads: list[float] = []
    centroid_distances: list[tuple[int, float]] = []
    for step in range(1, steps + 1):
        sim.step()
        history.append(sim.metrics())
        spreads.append(mean_spatial_spread(sim.positions, params))
        if sim.leader_mask.any() and (~sim.leader_mask).any():
            centroid_distances.append(
                (
                    step,
                    mean_follower_waypoint_distance(
                        sim.positions,
                        sim.leader_mask,
                        sim._leader_waypoint(),
                        params,
                    ),
                )
            )
    tail_start_step = max(0, len(history) // 2)
    tail = history[tail_start_step:]
    tail_spreads = spreads[max(0, tail_start_step - 1):]
    tail_centroid = [
        distance
        for step, distance in centroid_distances
        if step >= tail_start_step
    ]

    def tail_mean(key: str) -> float:
        values = [row[key] for row in tail if np.isfinite(row[key])]
        return float(np.mean(values)) if values else float("nan")

    summary = {
        "polarization_tail": tail_mean("polarization"),
        "mean_speed_tail": tail_mean("mean_speed"),
        "mean_nearest_tail": tail_mean("mean_nearest_distance"),
        "spread_tail": float(np.mean(tail_spreads)) if tail_spreads else float("nan"),
        "leader_distance_tail": tail_mean("leader_distance_mean"),
        "leader_reach_tail": tail_mean("leader_reach_fraction"),
        "follower_leader_alignment_tail": tail_mean(
            "follower_leader_velocity_alignment"
        ),
        "follower_waypoint_alignment_tail": tail_mean(
            "follower_waypoint_velocity_alignment"
        ),
        "follower_centroid_to_waypoint_tail": (
            float(np.mean(tail_centroid)) if tail_centroid else float("nan")
        ),
        "predator_distance_mean_tail": tail_mean("predator_distance_mean"),
        "predator_distance_min_tail": tail_mean("predator_distance_min"),
        "within_avoidance_tail": tail_mean("within_avoidance_fraction"),
    }
    for key in (
        "polarization",
        "mean_speed",
        "mean_nearest_distance",
        "leader_distance_mean",
        "leader_reach_fraction",
        "follower_leader_velocity_alignment",
        "follower_waypoint_velocity_alignment",
        "predator_distance_mean",
        "predator_distance_min",
        "within_avoidance_fraction",
    ):
        summary[f"{key}_tail_valid_samples"] = float(
            sum(np.isfinite(row[key]) for row in tail)
        )
    summary["spread_tail_valid_samples"] = float(
        sum(np.isfinite(value) for value in tail_spreads)
    )
    summary["follower_centroid_to_waypoint_tail_valid_samples"] = float(
        sum(np.isfinite(value) for value in tail_centroid)
    )
    return summary


def mean_follower_waypoint_distance(
    positions: np.ndarray,
    leader_mask: np.ndarray,
    waypoint: np.ndarray,
    params: FlightParams,
) -> float:
    """Distance from followers' mean displacement to a waypoint."""
    displacement = positions[~leader_mask] - waypoint
    if params.boundary == "wrap":
        size = np.asarray(params.world_size, dtype=float)
        displacement = (displacement + size / 2.0) % size - size / 2.0
    scale = float(np.max(np.abs(displacement)))
    mean_displacement = (
        np.mean(displacement / scale, axis=0) * scale
        if scale > 0.0
        else np.zeros(displacement.shape[1], dtype=float)
    )
    return float(np.hypot.reduce(np.abs(mean_displacement)))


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
    incomplete_marker = args.output / ".parameter-sweeps-output-incomplete"
    if incomplete_marker.exists():
        raise RuntimeError(
            "incomplete parameter-sweep output publication detected: "
            f"{incomplete_marker}; inspect or restore the output files before "
            "removing this marker"
        )

    leader_records: list[dict[str, object]] = []
    for fraction in LEADER_FRACTIONS:
        for scale in PERCEPTION_SCALES:
            params = replace(
                base,
                leader_enabled=True,
                leader_fraction=fraction,
                perception_scale=scale,
                predator_enabled=False,
            )
            for seed in seeds:
                summary = run_sim(params, seed=seed, steps=args.steps)
                leader_records.append(
                    {
                        "leader_fraction": fraction,
                        "perception_scale": scale,
                        "seed": seed,
                        **summary,
                    }
                )
            print(f"leader fraction={fraction} scale={scale} done")

    predator_records: list[dict[str, object]] = []
    for weight in AVOIDANCE_WEIGHTS:
        for radius in AVOIDANCE_RADII:
            params = replace(
                base,
                leader_enabled=False,
                predator_enabled=True,
                avoidance_weight=weight,
                avoidance_radius=radius,
            )
            for seed in seeds:
                summary = run_sim(params, seed=seed, steps=args.steps)
                predator_records.append(
                    {
                        "avoidance_weight": weight,
                        "avoidance_radius": radius,
                        "seed": seed,
                        **summary,
                    }
                )
            print(f"predator weight={weight} radius={radius} done")

    metadata = {
        "base_params": asdict(base),
        "steps": args.steps,
        "seeds": seeds,
        "leader_fractions": LEADER_FRACTIONS,
        "perception_scales": PERCEPTION_SCALES,
        "avoidance_weights": AVOIDANCE_WEIGHTS,
        "avoidance_radii": AVOIDANCE_RADII,
    }
    metadata_text = json.dumps(metadata, indent=2) + "\n"
    destinations: list[tuple[Path, str]] = [
        (args.output / "metadata.json", metadata_text)
    ]
    for filename, records in (
        ("leader_sweep.csv", leader_records),
        ("predator_sweep.csv", predator_records),
    ):
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
        destinations.append((args.output / filename, buffer.getvalue()))

    temporary_paths: list[Path] = []
    try:
        for destination, text in destinations:
            temporary_paths.append(_stage_text(destination, text))
        try:
            with incomplete_marker.open("x", encoding="utf-8") as handle:
                handle.write(
                    "Parameter-sweep output publication is incomplete. Inspect "
                    "or restore metadata.json, leader_sweep.csv and "
                    "predator_sweep.csv before removing this marker.\n"
                )
        except FileExistsError as error:
            raise RuntimeError(
                "incomplete parameter-sweep output publication detected: "
                f"{incomplete_marker}; inspect or restore the output files "
                "before removing this marker"
            ) from error
        for temporary_path, (destination, _text) in zip(
            temporary_paths, destinations
        ):
            os.replace(temporary_path, destination)
        incomplete_marker.unlink()
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)
    print(f"saved sweeps to {args.output}")


if __name__ == "__main__":
    main()
