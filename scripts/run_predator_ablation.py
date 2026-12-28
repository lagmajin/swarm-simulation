#!/usr/bin/env python
"""Ablation: compare the same mixed-species swarm with and without a predator.

Conditions share the base config and seeds; only ``predator_enabled``
differs.  The predator greedily pursues the nearest prey and prey steer
away within the avoidance radius (see ``swarm_sim.flight``).

Example:
    python scripts/run_predator_ablation.py --steps 300 --seeds 0,1,2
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
from typing import Callable, TextIO

import numpy as np

from swarm_sim.cli_config import load_experiment_params
from swarm_sim.flight import FlightParams, FlightSimulation, mean_spatial_spread

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = (("predator_absent", False), ("predator_present", True))


def _atomic_write(path: Path, write_content: Callable[[TextIO], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            write_content(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _publish_outputs(
    output: Path,
    destinations: list[tuple[Path, Callable[[TextIO], None]]],
) -> None:
    """Publish the metadata/summary pair with an interruption marker."""
    marker = output / ".predator-ablation-output-incomplete"
    if marker.exists():
        raise RuntimeError(
            f"incomplete predator-ablation output detected: {marker}; inspect or "
            "restore metadata.json and summary.csv before removing the marker"
        )
    output.mkdir(parents=True, exist_ok=True)
    try:
        with marker.open("x", encoding="utf-8") as handle:
            handle.write(
                "Predator-ablation output publication is incomplete. Inspect or "
                "restore metadata.json and summary.csv before removing this marker.\n"
            )
    except FileExistsError as error:
        raise RuntimeError(
            f"incomplete predator-ablation output detected: {marker}; inspect or "
            "restore metadata.json and summary.csv before removing the marker"
        ) from error
    for destination, write_content in destinations:
        _atomic_write(destination, write_content)
    marker.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "experiments" / "flying_3d_mixed.json"
    )
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--n", type=int)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "predator-ablation"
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

    summary: dict[str, float] = {
        "polarization_tail_mean": tail_mean("polarization"),
        "mean_speed_tail_mean": tail_mean("mean_speed"),
        "mean_nearest_tail_mean": tail_mean("mean_nearest_distance"),
        "mean_neighbors_tail_mean": tail_mean("mean_neighbors"),
        "spread_tail_mean": float(np.mean(tail_spreads)) if tail_spreads else float("nan"),
        "inside_fraction_final": float(history[-1]["inside_fraction"]),
    }
    for key in ("predator_distance_mean", "predator_distance_min", "within_avoidance_fraction"):
        summary[f"{key}_tail_mean"] = tail_mean(key)
    for key in (
        "polarization",
        "mean_speed",
        "mean_nearest_distance",
        "mean_neighbors",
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

    records: list[dict[str, object]] = []
    metadata: dict[str, object] = {
        "base_params": asdict(replace(base, predator_enabled=False)),
        "steps": args.steps,
        "seeds": seeds,
        "conditions": {name: enabled for name, enabled in CONDITIONS},
    }
    for condition, enabled in CONDITIONS:
        params = replace(base, predator_enabled=enabled)
        for seed in seeds:
            summary = run_condition(params, seed=seed, steps=args.steps)
            records.append({"condition": condition, "seed": seed, **summary})
            print(condition, f"seed={seed}", summary)

    def write_metadata(handle) -> None:
        handle.write(json.dumps(metadata, indent=2) + "\n")

    fieldnames = list(records[0])

    def write_summary(handle) -> None:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    _publish_outputs(
        args.output,
        [
            (args.output / "metadata.json", write_metadata),
            (args.output / "summary.csv", write_summary),
        ],
    )
    print(f"saved predator ablation summary to {args.output}")


if __name__ == "__main__":
    main()
