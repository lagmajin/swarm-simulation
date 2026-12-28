#!/usr/bin/env python
"""Check how trajectory estimates change under frame downsampling (stride).

For each stride, every agent's recorded steps are subsampled by `stride`
and speed / turn-rate summaries are computed from the subsampled
velocity sequence. Turn rate between consecutive subsampled samples is
the angle divided by that agent's actual elapsed time; this matters for
datasets with irregular timestamps or missing observations.

Example:
    python scripts/run_downsample_check.py --trajectory results/external-vanbreugel/converted_fly.csv
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import math
from numbers import Integral, Real
from pathlib import Path
import re

import numpy as np

from swarm_sim.calibration import load_trajectory


def _stable_norm(vector: np.ndarray) -> float:
    """Return a Euclidean norm without overflowing while squaring components."""
    with np.errstate(over="ignore"):
        return float(np.hypot.reduce(np.abs(vector)))


def _unit_direction(vector: np.ndarray) -> np.ndarray:
    """Normalize a heading even when its true norm exceeds float range."""
    scale = float(np.max(np.abs(vector)))
    if scale == 0.0:
        return np.zeros_like(vector)
    scaled = vector / scale
    return scaled / np.hypot.reduce(np.abs(scaled))


def nominal_frequency(dt: float | None, stride: int) -> float:
    """Return ``1 / (dt * stride)`` without overflowing the product."""
    if isinstance(stride, bool) or not isinstance(stride, Integral) or stride <= 0:
        raise ValueError("stride must be a positive integer")
    if dt is None:
        return float("nan")
    if isinstance(dt, bool) or not isinstance(dt, Real):
        raise ValueError("dt must be a finite positive number or None")
    try:
        dt = float(dt)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError("dt must be a finite positive number or None") from error
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a finite positive number or None")
    frequency = Fraction(1, 1) / (
        Fraction.from_float(dt) * int(stride)
    )
    try:
        return float(frequency)
    except OverflowError:
        return float("inf")


def summarise(data, stride: int) -> tuple[float, float, float]:
    """Return (speed_median, turn_median, turn_p95) for the given stride."""
    if isinstance(stride, bool) or not isinstance(stride, Integral) or stride <= 0:
        raise ValueError("stride must be a positive integer")
    speeds: list[float] = []
    turns: list[float] = []
    steps_by_agent: dict[int, list[int]] = defaultdict(list)
    all_steps = data.steps
    for step in all_steps:
        for agent_id in data.frames[step]:
            steps_by_agent[agent_id].append(step)
    for agent_id in data.species_by_agent:
        steps = steps_by_agent[agent_id][::stride]
        samples = [
            (data.times[step], data.frames[step][agent_id][1])
            for step in steps
        ]
        velocities = [velocity for _time, velocity in samples]
        speeds.extend(_stable_norm(velocity) for velocity in velocities)
        for (first_time, first), (second_time, second) in zip(samples[:-1], samples[1:]):
            first_speed = _stable_norm(first)
            second_speed = _stable_norm(second)
            if first_speed > 1e-9 and second_speed > 1e-9:
                cosine = float(
                    np.dot(_unit_direction(first), _unit_direction(second))
                )
                angle = float(np.arccos(np.clip(cosine, -1.0, 1.0)))
                elapsed = second_time - first_time
                if elapsed > 0:
                    turns.append(angle / elapsed)
    if speeds:
        speed_scale = max(speeds)
        if not np.isfinite(speed_scale):
            speed_median = float(np.median(speeds))
        elif speed_scale:
            speed_median = float(
                np.median(np.asarray(speeds) / speed_scale) * speed_scale
            )
        else:
            speed_median = 0.0
    else:
        speed_median = float("nan")
    if turns:
        turns_array = np.asarray(turns)
        turn_median = float(np.median(turns_array))
        turn_p95 = float(np.percentile(turns_array, 95))
    else:
        turn_median = float("nan")
        turn_p95 = float("nan")
    return speed_median, turn_median, turn_p95


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=Path("results/external-vanbreugel/converted_fly.csv"),
    )
    parser.add_argument("--strides", default="1,5,10,20")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stride_texts = [value.strip() for value in args.strides.split(",")]
    if not stride_texts or any(not value for value in stride_texts):
        raise SystemExit("--strides must be a comma-separated list of positive integers")
    strides: list[int] = []
    for stride_text in stride_texts:
        if re.fullmatch(r"[0-9]+", stride_text) is None:
            raise SystemExit(
                f"invalid stride {stride_text!r}: expected a positive integer"
            )
        try:
            stride = int(stride_text)
        except ValueError as error:
            raise SystemExit(
                f"invalid stride {stride_text!r}: expected a positive integer"
            ) from error
        if stride <= 0:
            raise SystemExit(f"invalid stride {stride}: expected a positive integer")
        strides.append(stride)
    if len(set(strides)) != len(strides):
        raise SystemExit("--strides must not contain duplicates")

    data = load_trajectory(args.trajectory)
    for stride in strides:
        speed_median, turn_median, turn_p95 = summarise(data, stride)
        nominal_hz = nominal_frequency(data.dt, stride)
        frequency_label = (
            f"{nominal_hz:g} Hz nominal"
            if math.isfinite(nominal_hz)
            else "sampling frequency unknown"
        )
        print(
            f"stride={stride} ({frequency_label}): "
            f"speed_median={speed_median:.3f} turn_median={turn_median:.2f} "
            f"turn_p95={turn_p95:.2f}"
        )


if __name__ == "__main__":
    main()
