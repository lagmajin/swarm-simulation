#!/usr/bin/env python
"""Decompose the post-removal polarization rebound with instrumentation.

After leader removal, conditions independently change noise level and the
turn-rate limit.  Per-step wall-collision rate and velocity persistence
(from ``FlightSimulation.metrics``) are logged alongside polarization to
identify what restores polarization after the +200-step dip.

Example:
    python scripts/run_rebound_mechanism.py --steps 600 --removal-step 300
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from swarm_sim.cli_config import load_experiment_params
from swarm_sim.flight import FlightParams, FlightSimulation

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("full", "no_noise", "triple_noise", "unlimited_turn")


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
    parser.add_argument("--snapshot-every", type=int, default=5)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "rebound-mechanism"
    )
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

    def unit_rows(velocities: np.ndarray) -> np.ndarray:
        scale = np.max(np.abs(velocities), axis=1, keepdims=True)
        scaled = np.divide(
            velocities,
            scale,
            out=np.zeros_like(velocities),
            where=scale > 0.0,
        )
        norm = np.hypot.reduce(np.abs(scaled), axis=1, keepdims=True)
        return np.divide(
            scaled,
            norm,
            out=np.zeros_like(scaled),
            where=norm > 0.0,
        )

    follower_unit = unit_rows(follower_velocities)
    leader_unit = unit_rows(leader_velocities)
    return float(np.sum(follower_unit * leader_unit, axis=1).mean())


def run_condition(base, condition, seed, steps, removal_step, snapshot_every):
    sim = FlightSimulation(base, seed=seed)
    former_mask = sim.leader_mask.copy()
    series: list[dict[str, float]] = []
    snapshots = []
    for step in range(steps + 1):
        if step == removal_step:
            sim.remove_leaders()
            if condition == "no_noise":
                sim.params = replace(sim.params, noise=0.0)
            elif condition == "triple_noise":
                sim.params = replace(sim.params, noise=base.noise * 3.0)
            elif condition == "unlimited_turn":
                sim.max_turn_rates[:] = 100.0
        metrics = sim.metrics()
        series.append(
            {
                "step": float(step),
                "polarization": float(metrics["polarization"]),
                "wall_collision_rate": float(metrics["wall_collision_rate"]),
                "velocity_persistence": float(metrics["velocity_persistence"]),
                "former_leader_alignment": former_leader_alignment(sim, former_mask),
                "mean_speed": float(metrics["mean_speed"]),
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


def window_mean(series, key, start, end):
    values = [r[key] for r in series if start <= r["step"] < end and np.isfinite(r[key])]
    return float(np.mean(values)) if values else float("nan")


def save_trajectory(path, snapshots, params, seed):
    path = Path(path)
    dim_names = ("x", "y", "z")[: params.dimensions]
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=path.suffix or ".tmp",
            newline="",
            encoding="utf-8",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer = csv.writer(handle)
            writer.writerow(
                ["run_id", "step", "time", "agent_id", "species", "role", *dim_names, *[f"v_{d}" for d in dim_names]]
            )
            for step, positions, velocities, species, roles in snapshots:
                for agent_id, (position, velocity) in enumerate(zip(positions, velocities)):
                    writer.writerow(
                        [f"seed{seed}", step, step * params.dt, agent_id, species[agent_id], roles[agent_id], *position.tolist(), *velocity.tolist()]
                    )
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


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
    if not 0 < args.removal_step < args.steps:
        raise SystemExit("--removal-step must be positive and less than --steps")
    if args.snapshot_every < 1:
        raise SystemExit("--snapshot-every must be positive")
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
            dip_start = args.removal_step + 100
            dip_end = min(args.steps + 1, args.removal_step + 250)
            dip_values = [
                r["polarization"] for r in series if dip_start <= r["step"] < dip_end
            ]
            record: dict[str, object] = {
                "condition": condition,
                "seed": seed,
                "pre_polarization": window_mean(
                    series, "polarization", args.removal_step - 50, args.removal_step
                ),
                "dip_min_polarization": float(min(dip_values)) if dip_values else float("nan"),
                "polarization_at_100": window_mean(series, "polarization", args.removal_step + 100, args.removal_step + 120),
                "polarization_at_200": window_mean(series, "polarization", args.removal_step + 200, args.removal_step + 220),
                "polarization_at_300": window_mean(series, "polarization", args.removal_step + 300, args.removal_step + 320),
                "wall_rate_at_200": window_mean(series, "wall_collision_rate", args.removal_step + 200, args.removal_step + 220),
                "wall_rate_at_300": window_mean(series, "wall_collision_rate", args.removal_step + 300, args.removal_step + 320),
                "persistence_at_200": window_mean(series, "velocity_persistence", args.removal_step + 200, args.removal_step + 220),
                "persistence_at_300": window_mean(series, "velocity_persistence", args.removal_step + 300, args.removal_step + 320),
                "alignment_at_300": window_mean(series, "former_leader_alignment", args.removal_step + 300, args.removal_step + 320),
            }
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
    print(f"saved rebound mechanism results to {args.output}")


if __name__ == "__main__":
    main()
