"""Core Boids (flocking) simulation.

Implements Reynolds' three classic steering rules -- separation, alignment
and cohesion -- for point-like agents moving on a 2-D torus.  The neighbour
search is vectorised with NumPy (O(N^2) memory, fine for research-scale
flocks of a few thousand agents).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from numbers import Real

import numpy as np


def _contains_only_finite(values: np.ndarray) -> bool:
    try:
        return bool(np.all(np.isfinite(values)))
    except (TypeError, ValueError):
        return False


def _is_finite_number(value: Real) -> bool:
    try:
        return bool(np.isfinite(value))
    except (OverflowError, TypeError, ValueError):
        return False


def pairwise_deltas(positions: np.ndarray, width: float, height: float) -> np.ndarray:
    """All pairwise displacements ``r_j - r_i`` with the shortest torus offset.

    Returns an array of shape ``(N, N, 2)``.
    """
    try:
        positions = np.asarray(positions, dtype=float)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError("positions must contain finite numeric coordinates") from error
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions must have shape (agents, 2)")
    if not np.all(np.isfinite(positions)):
        raise ValueError("positions must contain only finite values")
    if any(isinstance(value, (bool, np.bool_)) for value in (width, height)):
        raise ValueError("width and height must be finite positive numbers")
    try:
        size = np.asarray([width, height], dtype=float)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError("width and height must be finite positive numbers") from error
    if not np.all(np.isfinite(size)) or np.any(size <= 0):
        raise ValueError("width and height must be finite positive numbers")
    wrapped = np.remainder(positions, size)
    delta = wrapped[None, :, :] - wrapped[:, None, :]
    delta = np.remainder(delta, size)
    half = size / 2.0
    indices = np.arange(len(positions))
    tie_direction = np.where(
        indices[None, :] > indices[:, None], 1.0, -1.0
    )[:, :, None]
    return np.where(
        delta == half,
        half * tie_direction,
        np.where(delta > half, delta - size, delta),
    )


@dataclass(frozen=True)
class BoidsParams:
    """Parameters of the Boids model.

    The world is a torus of ``width`` x ``height``; all lengths are in
    arbitrary simulation units.
    """

    n: int = 300
    width: float = 100.0
    height: float = 100.0
    perception: float = 8.0
    separation_radius: float = 4.0
    max_speed: float = 2.0
    min_speed: float = 1.0
    w_separation: float = 3.0
    w_alignment: float = 1.0
    w_cohesion: float = 0.5
    max_force: float = 0.5
    noise: float = 0.1
    dt: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.n, bool) or not isinstance(self.n, (int, np.integer)):
            raise ValueError("n must be an integer")
        if isinstance(self.n, np.integer):
            object.__setattr__(self, "n", int(self.n))
        for name, value in self.__dict__.items():
            if name == "n":
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be numeric")
            if not _is_finite_number(value):
                raise ValueError(f"{name} must be finite")
        if self.n < 1:
            raise ValueError("n must be positive")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("world size must be positive")
        if self.perception <= 0:
            raise ValueError("perception must be positive")
        if self.separation_radius <= 0:
            raise ValueError("separation_radius must be positive")
        if not 0.0 <= self.min_speed <= self.max_speed:
            raise ValueError("require 0 <= min_speed <= max_speed")
        if self.noise < 0:
            raise ValueError("noise must be non-negative")
        if any(
            weight < 0
            for weight in (self.w_separation, self.w_alignment, self.w_cohesion)
        ):
            raise ValueError("steering weights must be non-negative")
        if self.max_force <= 0:
            raise ValueError("max_force must be positive")
        if self.dt <= 0:
            raise ValueError("dt must be positive")


class Boids:
    """Stateful Boids simulation.

    Parameters
    ----------
    params:
        Model parameters (defaults to :class:`BoidsParams`).
    seed:
        Seed of the internal random generator, for reproducibility.
    """

    def __init__(self, params: BoidsParams | None = None, seed: int | None = None) -> None:
        if params is not None and not isinstance(params, BoidsParams):
            raise ValueError("params must be a BoidsParams instance or None")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
        ):
            raise ValueError("seed must be an integer or None")
        if seed is not None and seed < 0:
            raise ValueError("seed must be non-negative")
        self.params = params if params is not None else BoidsParams()
        self.rng = np.random.default_rng(seed)
        self.steps = 0
        p = self.params

        self.positions = self.rng.uniform(0.0, (p.width, p.height), size=(p.n, 2))
        angles = self.rng.uniform(0.0, 2.0 * np.pi, size=p.n)
        speeds = self.rng.uniform(p.min_speed, p.max_speed, size=p.n)
        headings = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        self.velocities = headings * speeds[:, None]

    def pairwise_deltas(self) -> np.ndarray:
        """Pairwise displacements ``r_j - r_i`` on the torus, shape (N, N, 2)."""
        return pairwise_deltas(self.positions, self.params.width, self.params.height)

    def step(self) -> None:
        """Advance the simulation by one time step."""
        p = self.params
        expected_shape = (p.n, 2)
        if (
            not isinstance(self.positions, np.ndarray)
            or not isinstance(self.velocities, np.ndarray)
            or self.positions.shape != expected_shape
            or self.velocities.shape != expected_shape
        ):
            raise ValueError(f"positions and velocities must have shape {expected_shape}")
        if not _contains_only_finite(self.positions) or not _contains_only_finite(
            self.velocities
        ):
            raise ValueError("positions and velocities must be finite")
        if not np.issubdtype(self.positions.dtype, np.floating) or not np.issubdtype(
            self.velocities.dtype, np.floating
        ):
            raise ValueError("positions and velocities must have floating-point dtype")
        previous_velocities = self.velocities.copy()
        delta = self.pairwise_deltas()
        dist = np.hypot.reduce(np.abs(delta), axis=-1)
        np.fill_diagonal(dist, np.inf)  # an agent is not its own neighbour

        neighbours = dist < p.perception
        close = dist < p.separation_radius
        counts = neighbours.sum(axis=1, keepdims=True)
        safe_counts = np.maximum(counts, 1)

        # Separation: steer away from too-close neighbours, weighted by 1/d.
        inverse = np.where(close, 1.0 / np.maximum(dist, 1e-12), 0.0)
        separation = -np.einsum("ij,ijk->ik", inverse, delta)

        # Alignment: steer towards the mean velocity of the neighbours.
        mean_velocity = (neighbours[:, :, None] * self.velocities[None, :, :]).sum(axis=1)
        mean_velocity /= safe_counts
        alignment = np.where(counts > 0, mean_velocity - self.velocities, 0.0)

        # Cohesion: steer towards the local centre of mass.
        mean_delta = (neighbours[:, :, None] * delta).sum(axis=1) / safe_counts
        cohesion = np.where(counts > 0, mean_delta, 0.0)

        accel = (
            p.w_separation * separation
            + p.w_alignment * alignment
            + p.w_cohesion * cohesion
        )

        # Cap the steering force (Reynolds): keeps separation from blowing up
        # in dense clusters and lets alignment build coherent flocks.
        norm = np.hypot.reduce(np.abs(accel), axis=1, keepdims=True)
        accel *= np.minimum(1.0, p.max_force / np.maximum(norm, 1e-12))

        rng_state = copy.deepcopy(self.rng.bit_generator.state)
        with np.errstate(over="ignore", invalid="ignore"):
            noise = p.noise * self.rng.normal(size=self.velocities.shape)
            self.velocities += (accel + noise) * p.dt
        if not _contains_only_finite(self.velocities):
            self.velocities[:] = previous_velocities
            self.rng.bit_generator.state = rng_state
            raise ValueError("step would produce non-finite velocities")
        self._limit_speed()
        if not _contains_only_finite(self.velocities):
            self.velocities[:] = previous_velocities
            self.rng.bit_generator.state = rng_state
            raise ValueError("step would produce non-finite velocities")
        size = np.array([p.width, p.height])
        with np.errstate(over="ignore", invalid="ignore"):
            next_positions = (self.positions + self.velocities * p.dt) % size
        if not _contains_only_finite(next_positions):
            self.velocities[:] = previous_velocities
            self.rng.bit_generator.state = rng_state
            raise ValueError("step would produce non-finite positions")
        self.positions = next_positions
        self.steps += 1

    def _limit_speed(self) -> None:
        p = self.params
        with np.errstate(over="ignore"):
            speed = np.hypot.reduce(np.abs(self.velocities), axis=1)
        stationary = speed == 0.0
        if p.min_speed > 0 and np.any(stationary):
            angles = self.rng.uniform(0.0, 2.0 * np.pi, size=int(stationary.sum()))
            self.velocities[stationary] = np.column_stack(
                (np.cos(angles), np.sin(angles))
            ) * p.min_speed
            speed[stationary] = p.min_speed
        moving = speed > 0.0
        target_speed = np.clip(speed, p.min_speed, p.max_speed)
        moving_velocity = self.velocities[moving]
        component_scale = np.max(np.abs(moving_velocity), axis=1, keepdims=True)
        scaled_velocity = moving_velocity / component_scale
        scaled_speed = np.hypot.reduce(np.abs(scaled_velocity), axis=1, keepdims=True)
        direction = scaled_velocity / scaled_speed
        self.velocities[moving] = direction * target_speed[moving, None]
