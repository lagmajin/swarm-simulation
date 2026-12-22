"""Order parameters and diagnostics for the Boids simulation."""

from __future__ import annotations

import numpy as np

from .boids import Boids, pairwise_deltas


def polarization(velocities: np.ndarray) -> float:
    """Global order parameter ``|mean unit velocity|`` in ``[0, 1]``.

    0 means fully disordered headings, 1 means perfect alignment.
    """
    speed = np.linalg.norm(velocities, axis=1, keepdims=True)
    headings = velocities / np.maximum(speed, 1e-12)
    return float(np.linalg.norm(headings.mean(axis=0)))


def nearest_neighbor_distances(
    positions: np.ndarray, width: float, height: float
) -> np.ndarray:
    """Distance to the closest other agent (torus metric), one per agent."""
    delta = pairwise_deltas(positions, width, height)
    dist = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(dist, np.inf)
    return dist.min(axis=1)


def neighbor_counts(sim: Boids) -> np.ndarray:
    """Number of agents within the perception radius, one per agent."""
    dist = np.linalg.norm(sim.pairwise_deltas(), axis=-1)
    np.fill_diagonal(dist, np.inf)
    return (dist < sim.params.perception).sum(axis=1)


def summary(sim: Boids) -> dict[str, float]:
    """Current diagnostics of the simulation, as a flat record."""
    p = sim.params
    nn = nearest_neighbor_distances(sim.positions, p.width, p.height)
    return {
        "step": float(sim.steps),
        "polarization": polarization(sim.velocities),
        "mean_speed": float(np.linalg.norm(sim.velocities, axis=1).mean()),
        "mean_nn_distance": float(nn.mean()),
        "mean_neighbors": float(neighbor_counts(sim).mean()),
    }
