#!/usr/bin/env python
"""Export a 3D flight trajectory as per-step OBJ point proxies for CG tools.

Example:
    python scripts/export_cg_points.py --trajectory results/flight/flying_3d/seed0/trajectory.csv
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from swarm_sim.cg_export import export_trajectory_obj

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results" / "cg-points" / "seed0"
    )
    parser.add_argument("--radius", type=float, default=0.3)
    args = parser.parse_args()
    if not math.isfinite(args.radius) or args.radius <= 0:
        raise SystemExit("--radius must be finite and positive")
    outputs = export_trajectory_obj(args.trajectory, args.output, radius=args.radius)
    print(f"exported {len(outputs)} OBJ frames to {args.output}")


if __name__ == "__main__":
    main()
