#!/usr/bin/env python
"""Ablation: positional-only leader following vs adding velocity alignment.

Conditions share the strongest coarse leader setting (fraction 0.30,
perception scale 3.0); only ``leader_velocity_weight`` differs.  The key
outcome is follower-to-nearest-leader velocity alignment, which stayed
near zero under the positional-only rule in the fine sweep.

Example:
    python scripts/run_leader_velocity_ablation.py --steps 300 --seeds 0,1,2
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
from swarm_sim.flight import FlightParams, FlightSimulation, mean_spatial_spread

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = (
    ("positional_only", 0.0),
    ("velocity_0.5", 0.5),
    ("velocity_1.5", 1.5),
)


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
        "--output", type=Path, default=ROOT / "results" / "leader-velocity-ablation"
    )
    return parser.parse_args()


def run_condition(params: FlightParams, seed: int, steps: int) -> dict[str, float]:
    sim = FlightSimulation(params, seed=seed)
    history = [sim.metrics()]
    spreads: list[float] = []
    for _ in range(steps):
        sim.step()
        history.append(sim.metrics())
        spreads.append(mean_spatial_spread(sim.positions, params))
    tail_start_step = max(0, len(history) // 2)
    tail = history[tail_start_step:]
    tail_spreads = spreads[max(0, tail_start_step - 1):]

    def tail_mean(key: str) -> float:
        values = [row[key] for row in tail if np.isfinite(row[key])]
        return float(np.mean(values)) if values else float("nan")

    summary = {
        "follower_leader_alignment_tail": tail_mean(
            "follower_leader_velocity_alignment"
        ),
        "follower_waypoint_alignment_tail": tail_mean(
            "follower_waypoint_velocity_alignment"
        ),
        "leader_reach_tail": tail_mean("leader_reach_fraction"),
        "polarization_tail": tail_mean("polarization"),
        "mean_speed_tail": tail_mean("mean_speed"),
        "mean_nearest_tail": tail_mean("mean_nearest_distance"),
        "spread_tail": float(np.mean(tail_spreads)) if tail_spreads else float("nan"),
    }
    for key in (
        "follower_leader_velocity_alignment",
        "follower_waypoint_velocity_alignment",
        "leader_reach_fraction",
        "polarization",
        "mean_speed",
        "mean_nearest_distance",
    ):
        summary[f"{key}_tail_valid_samples"] = float(
            sum(np.isfinite(row[key]) for row in tail)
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
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")
    if args.n is not None and args.n <= 0:
        raise SystemExit("--n must be positive")
    base = load_experiment_params(args.config, FlightParams, "flight")
    if args.n is not None:
        base = replace(base, n=args.n)

    records: list[dict[str, object]] = []
    metadata: dict[str, object] = {
        "base_params": asdict(base),
        "steps": args.steps,
        "seeds": seeds,
        "conditions": {name: weight for name, weight in CONDITIONS},
    }
    for condition, weight in CONDITIONS:
        params = replace(base, leader_velocity_weight=weight)
        for seed in seeds:
            summary = run_condition(params, seed=seed, steps=args.steps)
            records.append(
                {
                    "condition": condition,
                    "leader_velocity_weight": weight,
                    "seed": seed,
                    **summary,
                }
            )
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
    print(f"saved leader velocity ablation to {args.output}")


if __name__ == "__main__":
    main()
