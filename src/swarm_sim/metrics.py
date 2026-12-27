"""Order parameters and diagnostics for the Boids simulation."""

from __future__ import annotations

import numpy as np

from .boids import Boids, _contains_only_finite, pairwise_deltas


def _stable_speed(velocities: np.ndarray) -> np.ndarray:
    """Compute per-agent speed without overflowing while squaring components."""
    return np.hypot.reduce(np.abs(velocities), axis=1)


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
    return float(np.linalg.norm(headings.mean(axis=0)))


def nearest_neighbor_distances(
    positions: np.ndarray, width: float, height: float
) -> np.ndarray:
    """Distance to the closest other agent (torus metric), one per agent."""
    delta = pairwise_deltas(positions, width, height)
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
    if sim.positions.shape != expected_shape or sim.velocities.shape != expected_shape:
        raise ValueError(f"simulation positions and velocities must have shape {expected_shape}")
    if not _contains_only_finite(sim.positions) or not _contains_only_finite(
        sim.velocities
    ):
        raise ValueError("simulation positions and velocities must be finite")
    nn = nearest_neighbor_distances(sim.positions, p.width, p.height)
    speeds = _stable_speed(sim.velocities)
    speed_scale = float(np.max(speeds)) if len(speeds) else 0.0
    mean_speed = (
        float(np.mean(speeds / speed_scale) * speed_scale)
        if speed_scale
        else 0.0
    )
    return {
        "step": float(sim.steps),
        "polarization": polarization(sim.velocities),
        "mean_speed": mean_speed,
        "mean_nn_distance": float(nn.mean()),
        "mean_neighbors": float(neighbor_counts(sim).mean()),
    }
