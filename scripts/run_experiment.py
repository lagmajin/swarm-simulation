#!/usr/bin/env python
"""Run a Boids experiment and save metrics, plots and an animation.

Example
-------
python scripts/run_experiment.py --steps 500 --seed 0
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

from swarm_sim.boids import Boids, BoidsParams
from swarm_sim.metrics import summary
from swarm_sim.viz import plot_metrics, save_animation, save_snapshot

ROOT = Path(__file__).resolve().parents[1]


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
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return BoidsParams(**data)
    except OSError as error:
        raise SystemExit(f"cannot read config {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise SystemExit(f"invalid JSON in config {path}: {error}") from error
    except (TypeError, ValueError) as error:
        raise SystemExit(f"invalid boids config {path}: {error}") from error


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

    sim = Boids(params, seed=args.seed)
    out = args.output / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, float]] = []
    positions: list[np.ndarray] = []
    velocities: list[np.ndarray] = []
    for step in range(args.steps + 1):
        history.append(summary(sim))
        if step % args.snapshot_every == 0:
            positions.append(sim.positions.copy())
            velocities.append(sim.velocities.copy())
        if step < args.steps:
            sim.step()

    keys = list(history[0])
    table = np.array([[record[k] for k in keys] for record in history])
    np.savetxt(
        out / "metrics.csv",
        table,
        delimiter=",",
        header=",".join(keys),
        comments="",
    )

    plot_metrics(history, out / "metrics.png")
    save_snapshot(out / "final_state.png", sim)
    if not args.no_animation:
        save_animation(out / "flock.gif", positions, velocities, params)

    final = history[-1]
    print(f"saved to {out}")
    print(
        "final: polarization={polarization:.3f}  "
        "mean_nn_distance={mean_nn_distance:.2f}  "
        "mean_neighbors={mean_neighbors:.1f}".format(**final)
    )


if __name__ == "__main__":
    main()
