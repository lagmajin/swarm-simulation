#!/usr/bin/env python
"""Run a Boids experiment and save metrics, plots and an animation.

Example
-------
python scripts/run_experiment.py --steps 500 --seed 0
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")

import numpy as np

from swarm_sim.boids import Boids, BoidsParams
from swarm_sim.cli_config import load_experiment_params
from swarm_sim.metrics import summary
from swarm_sim.viz import plot_metrics, save_animation, save_snapshot

ROOT = Path(__file__).resolve().parents[1]


def _save_metrics_atomic(
    path: Path, table: np.ndarray, columns: list[str]
) -> None:
    """Write a metrics CSV without damaging a previous complete result."""
    path = Path(path)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=path.suffix or ".csv",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        np.savetxt(
            temporary_path,
            table,
            delimiter=",",
            header=",".join(columns),
            comments="",
        )
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _save_json_atomic(path: Path, payload: dict[str, object]) -> None:
    """Write experiment metadata without damaging a previous complete file."""
    path = Path(path)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=path.suffix or ".json",
            encoding="utf-8",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(json.dumps(payload, indent=2) + "\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "experiments" / "default.json",
        help="JSON file with BoidsParams overrides",
    )
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=None, help="override the number of agents")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--snapshot-every", type=int, default=5)
    parser.add_argument("--no-animation", action="store_true")
    return parser.parse_args()


def load_params(path: Path) -> BoidsParams:
    if not path.exists():
        return BoidsParams()
    return load_experiment_params(path, BoidsParams, "boids")


def main() -> None:
    args = parse_args()
    if args.steps < 0:
        raise SystemExit("--steps must be non-negative")
    if args.snapshot_every < 1:
        raise SystemExit("--snapshot-every must be positive")
    if args.seed < 0:
        raise SystemExit("--seed must be non-negative")
    if args.n is not None and args.n <= 0:
        raise SystemExit("--n must be positive")
    params = load_params(args.config)
    if args.n is not None:
        params = replace(params, n=args.n)

    out = args.output / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    incomplete_marker = out / ".boids-output-incomplete"
    if incomplete_marker.exists():
        raise RuntimeError(
            f"incomplete Boids output publication detected: {incomplete_marker}; "
            "inspect or restore the output files before removing the marker"
        )
    sim = Boids(params, seed=args.seed)

    history: list[dict[str, float]] = []
    positions: list[np.ndarray] = []
    velocities: list[np.ndarray] = []
    for step in range(args.steps + 1):
        history.append(summary(sim))
        if step % args.snapshot_every == 0 or step == args.steps:
            positions.append(sim.positions.copy())
            velocities.append(sim.velocities.copy())
        if step < args.steps:
            sim.step()

    keys = list(history[0])
    table = np.array([[record[k] for k in keys] for record in history])
    try:
        with incomplete_marker.open("x", encoding="utf-8") as marker:
            marker.write(
                "Boids output publication is incomplete. Inspect or restore "
                "metrics.csv, metrics.png, final_state.png, flock.gif and "
                "metadata.json before removing this marker.\n"
            )
    except FileExistsError as error:
        raise RuntimeError(
            f"incomplete Boids output publication detected: {incomplete_marker}; "
            "inspect or restore the output files before removing the marker"
        ) from error
    _save_metrics_atomic(out / "metrics.csv", table, keys)

    plot_metrics(history, out / "metrics.png")
    save_snapshot(out / "final_state.png", sim)
    if not args.no_animation:
        save_animation(out / "flock.gif", positions, velocities, params)
    else:
        (out / "flock.gif").unlink(missing_ok=True)
    _save_json_atomic(
        out / "metadata.json",
        {
            "model": "swarm_sim.boids.Boids",
            "config_path": str(args.config),
            "seed": args.seed,
            "steps": args.steps,
            "snapshot_every": args.snapshot_every,
            "animation_enabled": not args.no_animation,
            "params": asdict(params),
        },
    )
    incomplete_marker.unlink()

    final = history[-1]
    print(f"saved to {out}")
    print(
        "final: polarization={polarization:.3f}  "
        "mean_nn_distance={mean_nn_distance:.2f}  "
        "mean_neighbors={mean_neighbors:.1f}".format(**final)
    )


if __name__ == "__main__":
    main()
