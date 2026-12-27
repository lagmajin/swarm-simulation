#!/usr/bin/env python
"""Decompose the post-removal polarization rebound.

After leaders are removed at ``removal_step``, conditions independently
disable (a) separation steering and (b) reflective boundaries (switching to
open boundaries, so agents may leave).  If the rebound toward
polarization ~0.6 by +300 steps depends on one mechanism, disabling it
should remove the rebound while the other ablation keeps it.

Example:
    python scripts/run_rebound_ablation.py --steps 600 --removal-step 300
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from swarm_sim.cli_config import load_experiment_params
from swarm_sim.flight import FlightParams, FlightSimulation, mean_spatial_spread

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("full", "no_separation", "open_boundary", "no_separation_open")
HORIZONS = (0, 30, 100, 200, 300)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "experiments" / "flying_3d_leader_velocity.json",
    )
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--removal-step", type=int, default=300)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument(
        "--horizons",
        type=str,
        default=",".join(str(value) for value in HORIZONS),
        help="comma-separated non-negative steps after removal to summarize",
    )
    parser.add_argument("--snapshot-every", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "rebound-ablation")
    return parser.parse_args()


def former_leader_alignment(sim: FlightSimulation, former_mask: np.ndarray) -> float:
    if not former_mask.any() or former_mask.all():
        return float("nan")
    follower_velocities = sim.velocities[~former_mask]
    relative = (
        sim.positions[former_mask][None, :, :]
        - sim.positions[~former_mask][:, None, :]
    )
    if sim.params.boundary == "wrap":
        size = np.asarray(sim.params.world_size)
        relative = (relative + size / 2) % size - size / 2
    distances = np.hypot.reduce(np.abs(relative), axis=-1)
    nearest = np.argmin(distances, axis=1)
    leader_velocities = sim.velocities[former_mask][nearest]
    follower_unit = follower_velocities / np.maximum(
        np.hypot.reduce(np.abs(follower_velocities), axis=1, keepdims=True), 1e-12
    )
    leader_unit = leader_velocities / np.maximum(
        np.hypot.reduce(np.abs(leader_velocities), axis=1, keepdims=True), 1e-12
    )
    return float(np.sum(follower_unit * leader_unit, axis=1).mean())


def run_condition(
    base: FlightParams,
    condition: str,
    seed: int,
    steps: int,
    removal_step: int,
    snapshot_every: int,
) -> tuple[list[dict[str, float]], list[tuple[int, np.ndarray, np.ndarray, list[str], list[str]]]]:
    sim = FlightSimulation(base, seed=seed)
    former_mask = sim.leader_mask.copy()
    series: list[dict[str, float]] = []
    snapshots: list[tuple[int, np.ndarray, np.ndarray, list[str], list[str]]] = []
    for step in range(steps + 1):
        if step == removal_step:
            sim.remove_leaders()
            overrides = {}
            if condition in ("no_separation", "no_separation_open"):
                overrides["separation_weight"] = 0.0
            if condition in ("open_boundary", "no_separation_open"):
                overrides["boundary"] = "open"
            if overrides:
                sim.params = replace(sim.params, **overrides)
        metrics = sim.metrics()
        series.append(
            {
                "step": float(step),
                "polarization": float(metrics["polarization"]),
                "former_leader_alignment": former_leader_alignment(sim, former_mask),
                "mean_speed": float(metrics["mean_speed"]),
                "spread": mean_spatial_spread(sim.positions, sim.params),
                "inside_fraction": float(metrics["inside_fraction"]),
            }
        )
        if step % snapshot_every == 0 or step == steps:
            snapshots.append(
                (
                    step,
                    sim.positions.copy(),
                    sim.velocities.copy(),
                    list(sim.agent_species),
                    list(sim.agent_roles),
                )
            )
        if step < steps:
            sim.step()
    return series, snapshots


def window_mean(series: list[dict[str, float]], key: str, start: int, end: int) -> float:
    values = [
        row[key] for row in series if start <= row["step"] < end and np.isfinite(row[key])
    ]
    return float(np.mean(values)) if values else float("nan")


def window_valid_samples(
    series: list[dict[str, float]], key: str, start: int, end: int
) -> int:
    return sum(
        np.isfinite(row[key])
        for row in series
        if start <= row["step"] < end
    )


def save_trajectory(path: Path, snapshots, params: FlightParams, seed: int) -> None:
    dim_names = ("x", "y", "z")[: params.dimensions]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["run_id", "step", "time", "agent_id", "species", "role", *dim_names, *[f"v_{d}" for d in dim_names]]
        )
        for step, positions, velocities, species, roles in snapshots:
            for agent_id, (position, velocity) in enumerate(zip(positions, velocities)):
                writer.writerow(
                    [f"seed{seed}", step, step * params.dt, agent_id, species[agent_id], roles[agent_id], *position.tolist(), *velocity.tolist()]
                )


def main() -> None:
    args = parse_args()
    seed_texts = [value.strip() for value in args.seeds.split(",")]
    if not seed_texts or any(
        not value or not value.isascii() or not value.isdecimal()
        for value in seed_texts
    ):
        raise SystemExit("--seeds must be a comma-separated list of non-negative integers")
    seeds = [int(value) for value in seed_texts]
    if len(set(seeds)) != len(seeds):
        raise SystemExit("--seeds must not contain duplicates")
    if args.steps < 1 or not (0 < args.removal_step < args.steps):
        raise SystemExit("require 0 < removal-step < steps")
    if args.snapshot_every < 1:
        raise SystemExit("--snapshot-every must be positive")
    horizon_texts = [value.strip() for value in args.horizons.split(",")]
    if not horizon_texts or any(
        not value or not value.isascii() or not value.isdecimal()
        for value in horizon_texts
    ):
        raise SystemExit("--horizons must be a comma-separated list of non-negative integers")
    horizons = [int(value) for value in horizon_texts]
    if len(set(horizons)) != len(horizons):
        raise SystemExit("--horizons must not contain duplicates")
    base = load_experiment_params(args.config, FlightParams, "flight")
    args.output.mkdir(parents=True, exist_ok=True)

    summary_records: list[dict[str, object]] = []
    timeseries_records: list[dict[str, object]] = []
    for condition in CONDITIONS:
        for seed in seeds:
            series, snapshots = run_condition(
                base, condition, seed, args.steps, args.removal_step, args.snapshot_every
            )
            for row in series:
                timeseries_records.append({"condition": condition, "seed": seed, **row})
            record: dict[str, object] = {
                "condition": condition,
                "seed": seed,
                "pre_polarization": window_mean(
                    series,
                    "polarization",
                    max(0, args.removal_step - 50),
                    args.removal_step,
                ),
            }
            pre_start = max(0, args.removal_step - 50)
            record["pre_polarization_valid_samples"] = float(
                window_valid_samples(
                    series, "polarization", pre_start, args.removal_step
                )
            )
            for horizon in horizons:
                start = args.removal_step + horizon
                end = min(args.steps + 1, start + 20)
                if start <= args.steps:
                    record[f"polarization_at_{horizon}"] = window_mean(
                        series, "polarization", start, end
                    )
                    record[f"alignment_at_{horizon}"] = window_mean(
                        series, "former_leader_alignment", start, end
                    )
                    record[f"inside_at_{horizon}"] = window_mean(
                        series, "inside_fraction", start, end
                    )
                    record[f"polarization_at_{horizon}_valid_samples"] = float(
                        window_valid_samples(series, "polarization", start, end)
                    )
                    record[f"alignment_at_{horizon}_valid_samples"] = float(
                        window_valid_samples(
                            series, "former_leader_alignment", start, end
                        )
                    )
                    record[f"inside_at_{horizon}_valid_samples"] = float(
                        window_valid_samples(series, "inside_fraction", start, end)
                    )
                else:
                    record[f"polarization_at_{horizon}"] = float("nan")
                    record[f"alignment_at_{horizon}"] = float("nan")
                    record[f"inside_at_{horizon}"] = float("nan")
                    record[f"polarization_at_{horizon}_valid_samples"] = 0.0
                    record[f"alignment_at_{horizon}_valid_samples"] = 0.0
                    record[f"inside_at_{horizon}_valid_samples"] = 0.0
            summary_records.append(record)
            print(condition, f"seed={seed}", record)
            if seed == seeds[0]:
                save_trajectory(
                    args.output / f"trajectory_{condition}_seed{seed}.csv",
                    snapshots,
                    base,
                    seed,
                )

    metadata = {
        "base_params": asdict(base),
        "steps": args.steps,
        "removal_step": args.removal_step,
        "seeds": seeds,
        "conditions": list(CONDITIONS),
        "horizons": horizons,
        "window": 20,
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output / "timeseries.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(timeseries_records[0]))
        writer.writeheader()
        writer.writerows(timeseries_records)
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_records[0]))
        writer.writeheader()
        writer.writerows(summary_records)
    print(f"saved rebound ablation to {args.output}")


if __name__ == "__main__":
    main()
