"""Matplotlib helpers: snapshots, animations and metric plots."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from .boids import Boids, BoidsParams


def _contains_only_finite(values: np.ndarray) -> bool:
    try:
        return bool(np.all(np.isfinite(values)))
    except (TypeError, ValueError):
        return False


def _finite_status(value: Real) -> tuple[bool, bool]:
    """Return (is finite, is NaN), treating float-conversion overflow as invalid."""
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError):
        return False, False
    return math.isfinite(converted), math.isnan(converted)


def _savefig_atomic(fig: plt.Figure, path: Path, dpi: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=path.suffix or ".png",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        fig.savefig(temporary_path, dpi=dpi)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _draw(
    ax: plt.Axes,
    positions: np.ndarray,
    velocities: np.ndarray,
    params: BoidsParams,
) -> None:
    component_scale = np.max(np.abs(velocities), axis=1)
    moving = component_scale > 0
    if np.any(moving):
        scaled_velocity = velocities[moving] / component_scale[moving, None]
        scaled_speed = np.hypot.reduce(np.abs(scaled_velocity), axis=1)
        heading = scaled_velocity / scaled_speed[:, None]
        color_speed = (
            np.minimum(
                component_scale[moving],
                params.max_speed / scaled_speed,
            )
            * scaled_speed
        )
        arrow = heading * (params.perception * 0.35)
        ax.quiver(
            positions[moving, 0],
            positions[moving, 1],
            arrow[:, 0],
            arrow[:, 1],
            color_speed,
            cmap="viridis",
            clim=(params.min_speed, params.max_speed),
            pivot="middle",
            scale_units="xy",
            scale=1.0,
            width=0.004,
        )
    ax.set_xlim(0, params.width)
    ax.set_ylim(0, params.height)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def save_snapshot(path: Path, sim: Boids) -> None:
    """Save the current state of the flock as a PNG."""
    path = Path(path)
    if path.suffix and path.suffix.lower() != ".png":
        raise ValueError("snapshot output path must use a .png suffix")
    expected_shape = (sim.params.n, 2)
    if (
        not isinstance(sim.positions, np.ndarray)
        or not isinstance(sim.velocities, np.ndarray)
        or sim.positions.shape != expected_shape
        or sim.velocities.shape != expected_shape
    ):
        raise ValueError(f"simulation positions and velocities must have shape {expected_shape}")
    if not _contains_only_finite(sim.positions) or not _contains_only_finite(
        sim.velocities
    ):
        raise ValueError("simulation positions and velocities must be finite")
    fig, ax = plt.subplots(figsize=(6, 6))
    try:
        _draw(ax, sim.positions, sim.velocities, sim.params)
        ax.set_title(f"t = {sim.steps}")
        fig.tight_layout()
        _savefig_atomic(fig, path, dpi=150)
    finally:
        plt.close(fig)


def save_animation(
    path: Path,
    positions: Sequence[np.ndarray],
    velocities: Sequence[np.ndarray],
    params: BoidsParams,
    fps: int = 20,
) -> None:
    """Save a recorded trajectory as a GIF animation."""
    if len(positions) == 0:
        raise ValueError("animation requires at least one recorded frame")
    if len(positions) != len(velocities):
        raise ValueError("positions and velocities must contain the same frame count")
    if isinstance(fps, bool) or not isinstance(fps, (int, np.integer)) or fps <= 0:
        raise ValueError("fps must be a positive integer")
    if fps > 100:
        raise ValueError("fps must not exceed 100 for GIF frame timing")
    path = Path(path)
    if path.suffix and path.suffix.lower() != ".gif":
        raise ValueError("animation output path must use a .gif suffix")
    expected_shape = (params.n, 2)
    for frame, (position, velocity) in enumerate(zip(positions, velocities)):
        if (
            not isinstance(position, np.ndarray)
            or not isinstance(velocity, np.ndarray)
            or position.shape != expected_shape
            or velocity.shape != expected_shape
        ):
            raise ValueError(
                f"animation frame {frame} positions and velocities must have shape "
                f"{expected_shape}"
            )
        if not _contains_only_finite(position) or not _contains_only_finite(velocity):
            raise ValueError(
                f"animation frame {frame} positions and velocities must be finite"
            )
    fig, ax = plt.subplots(figsize=(6, 6))

    def update(frame: int) -> None:
        ax.clear()
        _draw(ax, positions[frame], velocities[frame], params)
        ax.set_title(f"frame {frame}")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        anim = FuncAnimation(fig, update, frames=len(positions), blit=False)
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".gif",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        anim.save(temporary_path, writer=PillowWriter(fps=fps))
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        plt.close(fig)


def plot_metrics(history: Sequence[dict[str, float]], path: Path) -> None:
    """Plot the diagnostic time series recorded during an experiment."""
    if len(history) == 0:
        raise ValueError("metric plot requires at least one history record")
    panels = [
        ("polarization", "Polarization (order parameter)"),
        ("mean_nn_distance", "Mean nearest-neighbour distance"),
        ("mean_neighbors", "Mean neighbours"),
    ]
    required = {"step", *(key for key, _label in panels)}
    steps: list[float] = []
    for index, record in enumerate(history):
        if not isinstance(record, Mapping):
            raise ValueError(f"metric history record {index} must be a mapping")
        missing = required.difference(record)
        if missing:
            raise ValueError(
                f"metric history record {index} is missing required fields: "
                f"{sorted(missing)}"
            )
        step = record["step"]
        if (
            isinstance(step, bool)
            or not isinstance(step, Real)
            or not _finite_status(step)[0]
        ):
            raise ValueError(f"metric history record {index} has an invalid step")
        if index and step <= steps[-1]:
            raise ValueError("metric history steps must be strictly increasing")
        steps.append(float(step))
        for key, _label in panels:
            value = record[key]
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(
                    f"metric history record {index} has a non-numeric {key}"
                )
            is_finite, is_nan = _finite_status(value)
            if not is_finite and not (key == "mean_nn_distance" and is_nan):
                raise ValueError(
                    f"metric history record {index} has a non-finite {key}"
                )
    fig, axes = plt.subplots(len(panels), 1, figsize=(7, 7), sharex=True)
    try:
        for ax, (key, label) in zip(axes, panels):
            ax.plot(steps, [record[key] for record in history], lw=1.2)
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
        axes[-1].set_xlabel("step")
        fig.tight_layout(h_pad=2.0)
        _savefig_atomic(fig, path, dpi=150)
    finally:
        plt.close(fig)
