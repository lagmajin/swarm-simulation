#!/usr/bin/env python
"""Ablation: compare the same mixed-species swarm with and without leaders.

Leaders (a deterministic subset) steer toward a moving waypoint; followers
within their perception radius steer toward their nearest leader.  See
``swarm_sim.flight`` for the exact rules.

Example:
    python scripts/run_leader_ablation.py --steps 300 --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from swarm_sim.cli_config import load_experiment_params
from swarm_sim.flight import (
    FlightParams,
    FlightSimulation,
    mean_spatial_spread,
    pairwise_deltas,
)

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = (("leader_absent", False), ("leader_present", True))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "experiments" / "flying_3d_mixed.json"
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--n", type=int)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "leader-ablation"
    )
    return parser.parse_args()


def follower_centroid_waypoint_distance(
    positions: np.ndarray,
    leader_mask: np.ndarray,
    waypoint: np.ndarray,
    params: FlightParams,
) -> float:
    """Distance from followers' centroid to waypoint in boundary space."""
    if params.boundary == "wrap":
        points = np.concatenate((waypoint[None, :], positions[~leader_mask]), axis=0)
        displacement = pairwise_deltas(points, params.world_size, wrap=True)[0, 1:]
    else:
        displacement = positions[~leader_mask] - waypoint
    scale = float(np.max(np.abs(displacement)))
    mean_displacement = (
        np.mean(displacement / scale, axis=0) * scale
        if scale > 0.0
        else np.zeros(displacement.shape[1], dtype=float)
    )
    return float(np.hypot.reduce(np.abs(mean_displacement)))


def run_condition(params: FlightParams, seed: int, steps: int) -> dict[str, float]:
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
                    follower_centroid_waypoint_distance(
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

    summary: dict[str, float] = {
        "polarization_tail_mean": tail_mean("polarization"),
        "mean_speed_tail_mean": tail_mean("mean_speed"),
        "mean_nearest_tail_mean": tail_mean("mean_nearest_distance"),
        "spread_tail_mean": float(np.mean(tail_spreads)) if tail_spreads else float("nan"),
        "leader_count": float(history[-1]["leader_count"]),
        "follower_centroid_to_waypoint_tail_mean": (
            float(np.mean(tail_centroid)) if tail_centroid else float("nan")
        ),
    }
    for key in (
        "leader_distance_mean",
        "leader_reach_fraction",
        "follower_leader_velocity_alignment",
        "follower_waypoint_velocity_alignment",
    ):
        summary[f"{key}_tail_mean"] = tail_mean(key)
    for key in (
        "polarization",
        "mean_speed",
        "mean_nearest_distance",
        "leader_distance_mean",
        "leader_reach_fraction",
        "follower_leader_velocity_alignment",
        "follower_waypoint_velocity_alignment",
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
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")
    if args.n is not None and args.n <= 0:
        raise SystemExit("--n must be positive")
    base = load_experiment_params(args.config, FlightParams, "flight")
    if args.n is not None:
        base = replace(base, n=args.n)

    records: list[dict[str, object]] = []
    metadata: dict[str, object] = {
        "base_params": asdict(replace(base, leader_enabled=False)),
        "steps": args.steps,
        "seeds": seeds,
        "conditions": {name: enabled for name, enabled in CONDITIONS},
    }
    for condition, enabled in CONDITIONS:
        params = replace(
            base,
            leader_enabled=enabled,
            leader_fraction=0.05 if enabled else base.leader_fraction,
        )
        for seed in seeds:
            summary = run_condition(params, seed=seed, steps=args.steps)
            records.append({"condition": condition, "seed": seed, **summary})
            print(condition, f"seed={seed}", summary)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    fieldnames = list(records[0])
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"saved leader ablation summary to {args.output}")


if __name__ == "__main__":
    main()
