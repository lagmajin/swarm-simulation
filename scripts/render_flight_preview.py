#!/usr/bin/env python
"""Create a simple software-rendered PNG preview from a flight trajectory."""

from __future__ import annotations

import argparse
from pathlib import Path

from swarm_sim.cg_preview import render_flight_preview


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--predator-trajectory", type=Path)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        output = render_flight_preview(
            args.trajectory,
            args.output,
            args.step,
            args.predator_trajectory,
            width=args.width,
            height=args.height,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
    print(f"saved software flight preview to {output}")


if __name__ == "__main__":
    main()
