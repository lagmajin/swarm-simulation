#!/usr/bin/env python
"""Run a 2D/3D point-flight experiment and export CG-ready trajectories.

Example:
    python scripts/run_flight_experiment.py --config experiments/flying_3d.json --steps 300
"""

from __future__ import annotations

import argparse
import csv
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import tempfile

from swarm_sim.cli_config import load_experiment_params
from swarm_sim.flight import FlightParams, FlightSimulation

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int)
    parser.add_argument("--snapshot-every", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "flight")
    return parser.parse_args()


def load_params(path: Path) -> FlightParams:
    return load_experiment_params(path, FlightParams, "flight")


def _atomic_output_path(path: Path) -> Path:
    """Return a unique sibling temporary path for atomic output replacement."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=path.suffix or ".tmp",
        delete=False,
    ) as handle:
        return Path(handle.name)


def main() -> None:
    args = parse_args()
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")
    if args.snapshot_every < 1:
        raise SystemExit("--snapshot-every must be positive")
    if args.seed < 0:
        raise SystemExit("--seed must be non-negative")
    if args.n is not None and args.n <= 0:
        raise SystemExit("--n must be positive")
    params = load_params(args.config)
    if args.n is not None:
        params = replace(params, n=args.n)
    out = args.output / args.config.stem / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    incomplete_marker = out / ".flight-output-incomplete"
    if incomplete_marker.exists():
        raise RuntimeError(
            f"incomplete flight output publication detected: {incomplete_marker}; "
            "inspect or restore the output files before removing the marker"
        )
    sim = FlightSimulation(params, seed=args.seed)

    metadata = {
        "model": "swarm_sim.flight.FlightSimulation",
        "seed": args.seed,
        "steps": args.steps,
        "record_every": args.snapshot_every,
        "units": "arbitrary simulation units",
        "coordinate_system": "right-handed; dimensions ordered x,y[,z]",
        "params": asdict(params),
    }
    metadata_path = out / "metadata.json"
    trajectory_path = out / "trajectory.csv"
    metrics_path = out / "metrics.csv"
    predator_path = out / "predator.csv"
    temporary_metadata_path: Path | None = None
    temporary_trajectory_path: Path | None = None
    temporary_metrics_path: Path | None = None
    temporary_predator_path: Path | None = None
    try:
        temporary_metadata_path = _atomic_output_path(metadata_path)
        temporary_trajectory_path = _atomic_output_path(trajectory_path)
        temporary_metrics_path = _atomic_output_path(metrics_path)
        if params.predator_enabled:
            temporary_predator_path = _atomic_output_path(predator_path)
        dim_names = ("x", "y", "z")[: params.dimensions]
        with (
            (
                temporary_predator_path.open("w", newline="", encoding="utf-8")
                if temporary_predator_path is not None
                else nullcontext(None)
            )
            as predator_file,
            temporary_trajectory_path.open(
                "w", newline="", encoding="utf-8"
            ) as trajectory_file,
            temporary_metrics_path.open(
                "w", newline="", encoding="utf-8"
            ) as metrics_file,
        ):
            predator_writer = (
                csv.writer(predator_file) if predator_file is not None else None
            )
            if predator_writer is not None:
                predator_writer.writerow(
                    ["step", "time", *dim_names, *[f"v_{d}" for d in dim_names]]
                )
            trajectory = csv.writer(trajectory_file)
            trajectory.writerow(
                [
                    "run_id",
                    "step",
                    "time",
                    "agent_id",
                    "species",
                    "role",
                    *dim_names,
                    *[f"v_{d}" for d in dim_names],
                ]
            )
            metrics = csv.DictWriter(
                metrics_file,
                fieldnames=[
                    "step",
                    "wall_collision_rate",
                    "velocity_persistence",
                    "predator_distance_mean",
                    "predator_distance_min",
                    "within_avoidance_fraction",
                    "leader_count",
                    "leader_distance_mean",
                    "leader_reach_fraction",
                    "follower_leader_velocity_alignment",
                    "follower_waypoint_velocity_alignment",
                    "polarization",
                    "mean_speed",
                    "mean_nearest_distance",
                    "mean_neighbors",
                    "inside_fraction",
                ],
            )
            metrics.writeheader()
            for step in range(args.steps + 1):
                metrics.writerow(sim.metrics())
                if step % args.snapshot_every == 0 or step == args.steps:
                    time = step * params.dt
                    for agent_id, (position, velocity, species, role) in enumerate(
                        zip(sim.positions, sim.velocities, sim.agent_species, sim.agent_roles)
                    ):
                        trajectory.writerow(
                            [
                                f"seed{args.seed}",
                                step,
                                time,
                                agent_id,
                                species,
                                role,
                                *position.tolist(),
                                *velocity.tolist(),
                            ]
                        )
                if predator_writer is not None:
                    predator_writer.writerow(
                        [
                            step,
                            step * params.dt,
                            *sim.predator_positions[0].tolist(),
                            *sim.predator_velocities[0].tolist(),
                        ]
                    )
                if step < args.steps:
                    sim.step()

        assert temporary_metadata_path is not None
        assert temporary_trajectory_path is not None
        assert temporary_metrics_path is not None
        temporary_metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        # Keep the marker if publication fails or the process is interrupted.
        # A subsequent run must not silently overwrite potentially mixed results.
        with incomplete_marker.open("x", encoding="utf-8") as marker:
            marker.write(
                "Flight output publication is incomplete. Inspect or restore "
                "metadata.json, trajectory.csv, metrics.csv and predator.csv "
                "before removing this marker.\n"
            )
        os.replace(temporary_trajectory_path, trajectory_path)
        os.replace(temporary_metrics_path, metrics_path)
        if temporary_predator_path is not None:
            os.replace(temporary_predator_path, predator_path)
        else:
            predator_path.unlink(missing_ok=True)
        os.replace(temporary_metadata_path, metadata_path)
        incomplete_marker.unlink()
    finally:
        for temporary_path in (
            temporary_metadata_path,
            temporary_trajectory_path,
            temporary_metrics_path,
            temporary_predator_path,
        ):
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    print(f"saved trajectories and metrics to {out}")
    print(f"final: {sim.metrics()}")


if __name__ == "__main__":
    main()
