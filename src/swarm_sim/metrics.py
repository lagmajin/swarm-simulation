"""Order parameters and diagnostics for the Boids simulation."""

from __future__ import annotations

import numpy as np

from .boids import Boids, _contains_only_finite, pairwise_deltas


def _mean_speed(velocities: np.ndarray) -> float:
    """Compute mean speed without overflowing individual vector norms."""
    if len(velocities) == 0:
        return 0.0
    scale = float(np.max(np.abs(velocities)))
    if scale == 0.0:
        return 0.0
    scaled = velocities / scale
    scaled_speeds = np.hypot.reduce(np.abs(scaled), axis=1)
    with np.errstate(over="ignore"):
        return float(np.mean(scaled_speeds) * scale)


def _stable_mean(values: np.ndarray) -> float:
    """Average finite measurements without overflowing their intermediate sum."""
    scale = float(np.max(np.abs(values)))
    if scale == 0.0:
        return 0.0
    if not np.isfinite(scale):
        return float(np.mean(values))
    return float(np.mean(values / scale) * scale)


def polarization(velocities: np.ndarray) -> float:
    """Global order parameter ``|mean unit velocity|`` in ``[0, 1]``.

    0 means fully disordered headings, 1 means perfect alignment.
    """
    try:
        velocities = np.asarray(velocities, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("velocities must contain finite numeric 2D vectors") from error
    if velocities.ndim != 2 or velocities.shape[0] == 0 or velocities.shape[1] != 2:
        raise ValueError("velocities must have non-empty shape (agents, 2)")
    if not np.all(np.isfinite(velocities)):
        raise ValueError("velocities must contain only finite values")
    component_scale = np.max(np.abs(velocities), axis=1, keepdims=True)
    scaled = np.divide(
        velocities,
        component_scale,
        out=np.zeros_like(velocities),
        where=component_scale > 0.0,
    )
    scaled_speed = np.hypot.reduce(np.abs(scaled), axis=1, keepdims=True)
    headings = np.divide(
        scaled,
        scaled_speed,
        out=np.zeros_like(scaled),
        where=scaled_speed > 0.0,
    )
    return float(np.clip(np.linalg.norm(headings.mean(axis=0)), 0.0, 1.0))


def nearest_neighbor_distances(
    positions: np.ndarray, width: float, height: float
) -> np.ndarray:
    """Distance to the closest other agent (torus metric), one per agent."""
    delta = pairwise_deltas(positions, width, height)
    if delta.shape[0] == 0:
        return np.empty(0, dtype=float)
    if delta.shape[0] == 1:
        return np.full(1, np.nan)
    dist = np.hypot.reduce(np.abs(delta), axis=-1)
    np.fill_diagonal(dist, np.inf)
    return dist.min(axis=1)


def neighbor_counts(sim: Boids) -> np.ndarray:
    """Number of agents within the perception radius, one per agent."""
    dist = np.hypot.reduce(np.abs(sim.pairwise_deltas()), axis=-1)
    np.fill_diagonal(dist, np.inf)
    return (dist < sim.params.perception).sum(axis=1)


def summary(sim: Boids) -> dict[str, float]:
    """Current diagnostics of the simulation, as a flat record."""
    p = sim.params
    expected_shape = (p.n, 2)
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
    delta = sim.pairwise_deltas()
    distances = np.hypot.reduce(np.abs(delta), axis=-1)
    np.fill_diagonal(distances, np.inf)
    nearest = (
        np.full(p.n, np.nan)
        if p.n == 1
        else distances.min(axis=1)
    )
    mean_neighbors = float((distances < p.perception).sum(axis=1).mean())
    return {
        "step": float(sim.steps),
        "polarization": polarization(sim.velocities),
        "mean_speed": _mean_speed(sim.velocities),
        "mean_nn_distance": _stable_mean(nearest),
        "mean_neighbors": mean_neighbors,
    }
