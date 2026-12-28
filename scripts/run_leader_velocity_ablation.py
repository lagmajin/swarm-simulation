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
CONDITIONS = (
    ("positional_only", 0.0),
    ("velocity_0.5", 0.5),
    ("velocity_1.5", 1.5),
)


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
        "--output", type=Path, default=ROOT / "results" / "leader-velocity-ablation"
    )
    return parser.parse_args()


def run_condition(params: FlightParams, seed: int, steps: int) -> dict[str, float]:
    sim = FlightSimulation(params, seed=seed)
    if not sim.leader_mask.any() or sim.leader_mask.all():
        raise ValueError(
            f"seed {seed} must produce at least one leader and one follower "
            "for leader-velocity ablation"
        )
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
    if len(set(seeds)) != len(seeds):
        raise SystemExit("--seeds must not contain duplicates")
    if args.steps <= 0:
        raise SystemExit("--steps must be positive")
    if args.n is not None and args.n <= 0:
        raise SystemExit("--n must be positive")
    base = load_experiment_params(args.config, FlightParams, "flight")
    if args.n is not None:
        base = replace(base, n=args.n)
    if not base.leader_enabled:
        raise SystemExit(
            "--config must enable leaders for leader-velocity ablation"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    incomplete_marker = args.output / ".leader-velocity-output-incomplete"
    if incomplete_marker.exists():
        raise RuntimeError(
            "incomplete leader-velocity output publication detected: "
            f"{incomplete_marker}; inspect or restore the output files before "
            "removing the marker"
        )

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

    fieldnames = list(records[0])
    summary_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(summary_buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(records)
    destinations = (
        (args.output / "metadata.json", json.dumps(metadata, indent=2) + "\n"),
        (args.output / "summary.csv", summary_buffer.getvalue()),
    )
    temporary_paths: list[Path] = []
    try:
        for destination, text in destinations:
            temporary_paths.append(_stage_text(destination, text))
        try:
            with incomplete_marker.open("x", encoding="utf-8") as handle:
                handle.write(
                    "Leader-velocity output publication is incomplete. Inspect "
                    "or restore metadata.json and summary.csv before removing "
                    "this marker.\n"
                )
        except FileExistsError as error:
            raise RuntimeError(
                "incomplete leader-velocity output publication detected: "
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
    print(f"saved leader velocity ablation to {args.output}")


if __name__ == "__main__":
    main()
