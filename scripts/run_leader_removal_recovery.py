#!/usr/bin/env python
"""Leader-removal recovery experiment.

A mixed swarm with velocity-aligned leaders runs to ``removal_step``; in the
removal condition leaders are then disabled mid-run.  Polarization and
follower-to-former-leader velocity alignment are tracked before and after
removal (alignment is computed against the former leaders, whose velocities
keep evolving as ordinary agents after removal).

Example:
    python scripts/run_leader_removal_recovery.py --steps 600 --removal-step 300
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from swarm_sim.cli_config import load_experiment_params
from swarm_sim.flight import FlightParams, FlightSimulation, mean_spatial_spread

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("control", "removed")
HORIZONS = (10, 30, 100, 300)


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
        "--output", type=Path, default=ROOT / "results" / "leader-removal"
    )
    return parser.parse_args()


def former_leader_alignment(sim: FlightSimulation, former_leader_mask: np.ndarray) -> float:
    """Mean dot(v_follower, v_nearest_former_leader) in unit directions."""
    if not former_leader_mask.any() or former_leader_mask.all():
        return float("nan")
    follower_velocities = sim.velocities[~former_leader_mask]
    follower_positions = sim.positions[~former_leader_mask]
    leader_positions = sim.positions[former_leader_mask]
    relative = leader_positions[None, :, :] - follower_positions[:, None, :]
    if sim.params.boundary == "wrap":
        size = np.asarray(sim.params.world_size)
        relative = (relative + size / 2) % size - size / 2
    distances = np.hypot.reduce(np.abs(relative), axis=-1)
    nearest = np.argmin(distances, axis=1)
    leader_velocities = sim.velocities[former_leader_mask][nearest]
    follower_unit = follower_velocities / np.maximum(
        np.hypot.reduce(np.abs(follower_velocities), axis=1, keepdims=True), 1e-12
    )
    leader_unit = leader_velocities / np.maximum(
        np.hypot.reduce(np.abs(leader_velocities), axis=1, keepdims=True), 1e-12
    )
    return float(np.sum(follower_unit * leader_unit, axis=1).mean())


def run_condition(
    params: FlightParams,
    seed: int,
    steps: int,
    removal_step: int,
    remove: bool,
    snapshot_every: int,
) -> tuple[list[dict[str, float]], list[tuple[int, np.ndarray, np.ndarray, list[str], list[str]]]]:
    sim = FlightSimulation(params, seed=seed)
    former_leader_mask = sim.leader_mask.copy()
    if not former_leader_mask.any():
        raise ValueError(
            f"leader-removal recovery requires at least one leader (seed {seed})"
        )
    series: list[dict[str, float]] = []
    snapshots: list[tuple[int, np.ndarray, np.ndarray, list[str], list[str]]] = []
    for step in range(steps + 1):
        if remove and step == removal_step:
            sim.remove_leaders()
        metrics = sim.metrics()
        series.append(
            {
                "step": float(step),
                "polarization": float(metrics["polarization"]),
                "former_leader_alignment": former_leader_alignment(
                    sim, former_leader_mask
                ),
                "mean_nearest_distance": float(metrics["mean_nearest_distance"]),
                "spread": mean_spatial_spread(sim.positions, params),
                "leader_count": float(metrics["leader_count"]),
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
        start <= row["step"] < end and bool(np.isfinite(row[key]))
        for row in series
    )


def pre_removal_start(removal_step: int) -> int:
    return max(0, removal_step - 50)


def save_trajectory(
    path: Path,
    snapshots: list[tuple[int, np.ndarray, np.ndarray, list[str], list[str]]],
    params: FlightParams,
    seed: int,
) -> None:
    dim_names = ("x", "y", "z")[: params.dimensions]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["run_id", "step", "time", "agent_id", "species", "role", *dim_names, *[f"v_{d}" for d in dim_names]]
        )
        for step, positions, velocities, species, roles in snapshots:
            for agent_id, (position, velocity) in enumerate(zip(positions, velocities)):
                writer.writerow(
                    [
                        f"seed{seed}",
                        step,
                        step * params.dt,
                        agent_id,
                        species[agent_id],
                        roles[agent_id],
                        *position.tolist(),
                        *velocity.tolist(),
                    ]
                )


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
    if not base.leader_enabled or base.leader_fraction <= 0:
        raise SystemExit(
            "leader-removal recovery requires leader_enabled=true and "
            "leader_fraction > 0"
        )
    args.output.mkdir(parents=True, exist_ok=True)

    summary_records: list[dict[str, object]] = []
    timeseries_records: list[dict[str, object]] = []
    for condition in CONDITIONS:
        for seed in seeds:
            series, snapshots = run_condition(
                base,
                seed=seed,
                steps=args.steps,
                removal_step=args.removal_step,
                remove=condition == "removed",
                snapshot_every=args.snapshot_every,
            )
            for row in series:
                timeseries_records.append(
                    {"condition": condition, "seed": seed, **row}
                )
            record: dict[str, object] = {
                "condition": condition,
                "seed": seed,
                "pre_polarization": window_mean(
                    series,
                    "polarization",
                    pre_removal_start(args.removal_step),
                    args.removal_step,
                ),
                "pre_alignment": window_mean(
                    series,
                    "former_leader_alignment",
                    pre_removal_start(args.removal_step),
                    args.removal_step,
                ),
                "pre_polarization_valid_samples": window_valid_samples(
                    series,
                    "polarization",
                    pre_removal_start(args.removal_step),
                    args.removal_step,
                ),
                "pre_alignment_valid_samples": window_valid_samples(
                    series,
                    "former_leader_alignment",
                    pre_removal_start(args.removal_step),
                    args.removal_step,
                ),
            }
            for horizon in HORIZONS:
                start = args.removal_step + horizon
                end = min(args.steps + 1, start + 20)
                if start <= args.steps:
                    record[f"polarization_at_{horizon}"] = window_mean(
                        series, "polarization", start, end
                    )
                    record[f"alignment_at_{horizon}"] = window_mean(
                        series, "former_leader_alignment", start, end
                    )
                    record[f"polarization_at_{horizon}_valid_samples"] = (
                        window_valid_samples(series, "polarization", start, end)
                    )
                    record[f"alignment_at_{horizon}_valid_samples"] = (
                        window_valid_samples(
                            series, "former_leader_alignment", start, end
                        )
                    )
                else:
                    record[f"polarization_at_{horizon}"] = float("nan")
                    record[f"alignment_at_{horizon}"] = float("nan")
                    record[f"polarization_at_{horizon}_valid_samples"] = 0
                    record[f"alignment_at_{horizon}_valid_samples"] = 0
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
        "base_params": json.loads(json.dumps(base.__dict__, default=str)),
        "steps": args.steps,
        "removal_step": args.removal_step,
        "seeds": seeds,
        "horizons_after_removal": list(HORIZONS),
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
    print(f"saved leader-removal recovery results to {args.output}")


if __name__ == "__main__":
    main()
