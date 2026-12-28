#!/usr/bin/env python
"""Estimate species flight statistics from a trajectory CSV and compare them
with the current fly/mosquito profile hypotheses.

Input schema: step,time,agent_id,species,x,y[,z],v_x,v_y[,v_z]
Velocity columns may be omitted (derived from positions).  See
``swarm_sim.calibration`` for details and caveats.

Example:
    python scripts/calibrate_species.py --trajectory data/measured_flight.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from swarm_sim.calibration import compare_to_profiles, estimate_species_stats, load_trajectory

ROOT = Path(__file__).resolve().parents[1]


def _finite_or_none(value):
    """Represent unavailable floating-point estimates as standard null values."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--assume-species", choices=("fly", "mosquito"), default=None)
    parser.add_argument("--max-frames", type=int, default=0, help="subsample frames for neighbour stats (0 = all)")
    parser.add_argument("--max-agents-nn", type=int, default=0, help="subsample agents for neighbour stats (0 = all)")
    parser.add_argument("--wrap", action="store_true", help="treat neighbour distances as toroidal")
    parser.add_argument("--world-size", type=str, default=None, help="comma-separated world size, required with --wrap")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for option, value in (
        ("--max-frames", args.max_frames),
        ("--max-agents-nn", args.max_agents_nn),
    ):
        if value < 0:
            raise SystemExit(f"{option} must be zero or positive")
    world_size = None
    if args.wrap:
        if not args.world_size:
            raise SystemExit("--world-size is required with --wrap")
        try:
            world_size = tuple(float(value.strip()) for value in args.world_size.split(","))
        except ValueError as error:
            raise SystemExit(
                "--world-size must be a comma-separated list of positive numbers"
            ) from error
        if any(not math.isfinite(value) or value <= 0 for value in world_size):
            raise SystemExit(
                "--world-size must be a comma-separated list of finite positive numbers"
            )
    data = load_trajectory(args.trajectory, assume_species=args.assume_species)
    if args.wrap and (world_size is None or len(world_size) != data.dimensions):
        raise SystemExit("--world-size must contain one value per dimension")
    stats = estimate_species_stats(
        data,
        max_frames=args.max_frames,
        max_agents_nn=args.max_agents_nn,
        wrap=args.wrap,
        world_size=world_size,
    )
    comparisons = compare_to_profiles(stats)
    serialized_stats = {
        species: {key: _finite_or_none(value) for key, value in values.items()}
        for species, values in stats.items()
    }
    serialized_comparisons = [
        {key: _finite_or_none(value) for key, value in row.items()}
        for row in comparisons
    ]
    output_dir = args.output or (ROOT / "results" / "calibration" / args.trajectory.stem)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "trajectory": str(args.trajectory),
        "dimensions": data.dimensions,
        "velocity_derived": data.velocity_derived,
        "dt": data.dt,
        "steps": len(data.steps),
        "agents": len(data.species_by_agent),
        "species_by_agent": {str(k): v for k, v in sorted(data.species_by_agent.items())},
        "analysis": {
            "max_frames": args.max_frames,
            "max_agents_nn": args.max_agents_nn,
            "wrap": args.wrap,
            "world_size": list(world_size) if world_size is not None else None,
        },
        "stats": serialized_stats,
        "comparisons": serialized_comparisons,
        "note": (
            "Profile values are uncalibrated hypotheses. Ratios near 1 for "
            "p95-vs-max comparisons are consistent with the hypothesis range; "
            "they do not by themselves validate or refute a profile."
        ),
    }
    (output_dir / "calibration.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (output_dir / "species_stats.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["species"] + sorted(
            {key for values in stats.values() for key in values}
        )
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for species, values in sorted(serialized_stats.items()):
            writer.writerow({"species": species, **values})
    with (output_dir / "profile_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "species",
            "metric",
            "profile_field",
            "profile_value",
            "estimate",
            "ratio_estimate_over_profile",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(serialized_comparisons)
    print(f"calibration saved to {output_dir}")
    for row in comparisons:
        print(
            f"{row['species']}: {row['metric']} estimate={row['estimate']:.4g} "
            f"profile({row['profile_field']})={row['profile_value']:.4g} "
            f"ratio={row['ratio_estimate_over_profile']:.3f}"
        )


if __name__ == "__main__":
    main()
