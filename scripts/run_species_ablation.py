#!/usr/bin/env python
"""Ablation: compare fly-only, mosquito-only and mixed-species point swarms.

All conditions share the base config (world, dt, noise, weights); only the
per-species flight parameters differ, via ``species_mode="mixed"`` with a
mosquito fraction of 0, 1, or the configured value.  The archetype values
are uncalibrated hypotheses, so this compares model behaviour, not species.

Example:
    python scripts/run_species_ablation.py --steps 300 --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import csv
import os
import json
import re
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from swarm_sim.cli_config import load_experiment_params
from swarm_sim.flight import FlightParams, FlightSimulation
from swarm_sim.species import FLY, MOSQUITO

ROOT = Path(__file__).resolve().parents[1]
CONDITION_ENDPOINTS = (("fly_only", 0.0), ("mosquito_only", 1.0))


def _atomic_write(path: Path, write_content) -> None:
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


def _stage_output(path: Path, write_content) -> Path:
    """Write a complete output to a sibling temporary file for publication."""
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
        return temporary_path
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "experiments" / "flying_3d.json")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--n", type=int)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "species-ablation")
    return parser.parse_args()


def _mean_speed(velocities: np.ndarray) -> float:
    """Average vector speeds without overflowing individual norms."""
    if len(velocities) == 0:
        return 0.0
    scale = float(np.max(np.abs(velocities)))
    if scale == 0.0:
        return 0.0
    scaled = velocities / scale
    scaled_speeds = np.hypot.reduce(np.abs(scaled), axis=1)
    with np.errstate(over="ignore"):
        return float(np.mean(scaled_speeds) * scale)


def run_condition(params: FlightParams, seed: int, steps: int) -> dict[str, float]:
    sim = FlightSimulation(params, seed=seed)
    history = [sim.metrics()]
    for _ in range(steps):
        sim.step()
        history.append(sim.metrics())
    tail = history[max(0, len(history) // 2):]  # second half, after transients

    def tail_mean(key: str) -> float:
        values = [row[key] for row in tail if np.isfinite(row[key])]
        return float(np.mean(values)) if values else float("nan")

    summary: dict[str, float] = {
        "polarization_tail_mean": tail_mean("polarization"),
        "mean_speed_tail_mean": tail_mean("mean_speed"),
        "mean_nearest_tail_mean": tail_mean("mean_nearest_distance"),
        "mean_neighbors_tail_mean": tail_mean("mean_neighbors"),
        "inside_fraction_final": float(history[-1]["inside_fraction"]),
        "fly_count": float(sim.agent_species.count("fly")),
        "mosquito_count": float(sim.agent_species.count("mosquito")),
    }
    for key in ("polarization", "mean_speed", "mean_nearest_distance", "mean_neighbors"):
        summary[f"{key}_tail_valid_samples"] = float(
            sum(np.isfinite(row[key]) for row in tail)
        )
    for species_name in ("fly", "mosquito"):
        mask = np.array([name == species_name for name in sim.agent_species])
        summary[f"{species_name}_mean_speed_final"] = (
            _mean_speed(sim.velocities[mask]) if mask.any() else float("nan")
        )
    return summary


def main() -> None:
    args = parse_args()
    seed_texts = [value.strip() for value in args.seeds.split(",")]
    if not seed_texts or any(not value for value in seed_texts):
        raise SystemExit("--seeds must be a comma-separated list of non-negative integers")
    if any(re.fullmatch(r"[0-9]+", value) is None for value in seed_texts):
        raise SystemExit("--seeds must be a comma-separated list of non-negative integers")
    try:
        seeds = [int(value) for value in seed_texts]
    except ValueError as error:
        raise SystemExit(
            "--seeds must be a comma-separated list of non-negative integers"
        ) from error
    if any(seed < 0 for seed in seeds):
        raise SystemExit("--seeds must contain only non-negative integers")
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
    incomplete_marker = args.output / ".species-ablation-output-incomplete"
    if incomplete_marker.exists():
        raise RuntimeError(
            "incomplete species-ablation output publication detected: "
            f"{incomplete_marker}; inspect or restore the output files before "
            "removing the marker"
        )

    records: list[dict[str, object]] = []
    metadata: dict[str, object] = {
        "base_params": asdict(base),
        "steps": args.steps,
        "seeds": seeds,
        "conditions": {
            **dict(CONDITION_ENDPOINTS),
            "mixed": base.mosquito_fraction,
        },
        "species_flight_params": {
            "fly": asdict(FLY),
            "mosquito": asdict(MOSQUITO),
        },
        "note": "Archetype flight values are uncalibrated hypotheses, not measurements.",
    }
    conditions = (*CONDITION_ENDPOINTS, ("mixed", base.mosquito_fraction))
    for condition, fraction in conditions:
        params = replace(
            base, species_mode="mixed", mosquito_fraction=fraction, species_seed=0
        )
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

    destinations = (
        (args.output / "metadata.json", write_metadata),
        (args.output / "summary.csv", write_summary),
    )
    temporary_paths: list[Path] = []
    try:
        for destination, write_content in destinations:
            temporary_paths.append(_stage_output(destination, write_content))
        try:
            with incomplete_marker.open("x", encoding="utf-8") as handle:
                handle.write(
                    "Species-ablation output publication is incomplete. Inspect "
                    "or restore metadata.json and summary.csv before removing "
                    "this marker.\n"
                )
        except FileExistsError as error:
            raise RuntimeError(
                "incomplete species-ablation output publication detected: "
                f"{incomplete_marker}; inspect or restore the output files "
                "before removing the marker"
            ) from error
        for temporary_path, (destination, _write_content) in zip(temporary_paths, destinations):
            os.replace(temporary_path, destination)
        incomplete_marker.unlink()
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)
    print(f"saved ablation summary to {args.output}")


if __name__ == "__main__":
    main()
