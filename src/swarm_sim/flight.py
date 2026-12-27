"""Dimension-independent point-agent flight models for insect-flight studies.

This is a deliberately low-dimensional kinematic model, not an aerodynamics
solver.  Interaction rules are optional hypotheses, rather than assumptions
about every flying insect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from swarm_sim.species import FLY, MOSQUITO, assign_species


@dataclass(frozen=True)
class FlightParams:
    """Parameters for 2D or 3D point-agent flight."""

    n: int = 120
    dimensions: int = 2
    world_size: tuple[float, ...] | None = None
    boundary: str = "reflect"
    perception: float = 8.0
    separation_radius: float = 2.0
    min_speed: float = 0.4
    max_speed: float = 2.0
    max_acceleration: float = 0.35
    max_turn_rate: float = 1.2
    dt: float = 0.1
    noise: float = 0.08
    separation_weight: float = 1.0
    alignment_weight: float = 0.0
    cohesion_weight: float = 0.0
    target_weight: float = 0.0
    target: tuple[float, ...] | None = None
    wind: tuple[float, ...] | None = None
    # "uniform" uses the scalar fields above for every agent (legacy
    # behaviour).  "mixed" assigns fly/mosquito archetypes deterministically
    # and uses their per-species flight parameters instead.
    species_mode: str = "uniform"
    mosquito_fraction: float = 0.35
    species_seed: int = 0

    def __post_init__(self) -> None:
        if self.dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        if self.n < 1:
            raise ValueError("n must be positive")
        if self.boundary not in {"reflect", "wrap", "open"}:
            raise ValueError("boundary must be 'reflect', 'wrap', or 'open'")
        if self.world_size is None:
            object.__setattr__(self, "world_size", (50.0,) * self.dimensions)
        if len(self.world_size) != self.dimensions or any(x <= 0 for x in self.world_size):
            raise ValueError("world_size must contain one positive value per dimension")
        if self.target is not None and len(self.target) != self.dimensions:
            raise ValueError("target must contain one value per dimension")
        if self.wind is not None and len(self.wind) != self.dimensions:
            raise ValueError("wind must contain one value per dimension")
        if self.perception <= 0 or self.separation_radius <= 0:
            raise ValueError("perception and separation_radius must be positive")
        if not 0 <= self.min_speed <= self.max_speed:
            raise ValueError("require 0 <= min_speed <= max_speed")
        if self.max_acceleration <= 0 or self.max_turn_rate <= 0 or self.dt <= 0:
            raise ValueError("acceleration, turn rate and dt must be positive")
        if self.noise < 0:
            raise ValueError("noise must be non-negative")
        if self.species_mode not in {"uniform", "mixed"}:
            raise ValueError("species_mode must be 'uniform' or 'mixed'")
        if not 0.0 <= self.mosquito_fraction <= 1.0:
            raise ValueError("mosquito_fraction must be in [0, 1]")


def pairwise_deltas(positions: np.ndarray, world_size: tuple[float, ...], wrap: bool) -> np.ndarray:
    """Return displacement ``j - i`` for all pairs, optionally shortest-wrap."""
    delta = positions[None, :, :] - positions[:, None, :]
    if wrap:
        size = np.asarray(world_size)
        delta = (delta + size / 2) % size - size / 2
    return delta


class FlightSimulation:
    """Reproducible kinematic point-agent flight simulation."""

    def __init__(self, params: FlightParams | None = None, seed: int | None = None) -> None:
        self.params = params or FlightParams()
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.steps = 0
        p = self.params
        size = np.asarray(p.world_size)
        self.positions = self.rng.uniform(0.05 * size, 0.95 * size, size=(p.n, p.dimensions))
        directions = self.rng.normal(size=(p.n, p.dimensions))
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
        speeds = self.rng.uniform(p.min_speed, p.max_speed, size=(p.n, 1))
        self.velocities = directions * speeds
        self.agent_ids = np.arange(p.n, dtype=np.int64)
        self._init_species_parameters()

    def _init_species_parameters(self) -> None:
        p = self.params
        if p.species_mode == "mixed":
            self.agent_species = [
                assign_species(i, "mixed", p.mosquito_fraction, p.species_seed)
                for i in range(p.n)
            ]
            mosquito = np.array([name == "mosquito" for name in self.agent_species])

            def per_agent(fly_value: float, mosquito_value: float) -> np.ndarray:
                return np.where(mosquito, mosquito_value, fly_value).astype(float)

            self.min_speeds = per_agent(FLY.min_speed, MOSQUITO.min_speed)
            self.max_speeds = per_agent(FLY.max_speed, MOSQUITO.max_speed)
            self.max_accelerations = per_agent(FLY.max_acceleration, MOSQUITO.max_acceleration)
            self.max_turn_rates = per_agent(FLY.max_turn_rate, MOSQUITO.max_turn_rate)
            self.perceptions = per_agent(FLY.perception, MOSQUITO.perception)
            self.separation_radii = per_agent(FLY.separation_radius, MOSQUITO.separation_radius)
            # Bring initial speeds inside each archetype's own range.
            speed = np.maximum(np.linalg.norm(self.velocities, axis=1, keepdims=True), 1e-12)
            clipped = np.clip(speed[:, 0], self.min_speeds, self.max_speeds) / speed[:, 0]
            self.velocities *= clipped[:, None]
        else:
            self.agent_species = ["uniform"] * p.n
            self.min_speeds = np.full(p.n, p.min_speed)
            self.max_speeds = np.full(p.n, p.max_speed)
            self.max_accelerations = np.full(p.n, p.max_acceleration)
            self.max_turn_rates = np.full(p.n, p.max_turn_rate)
            self.perceptions = np.full(p.n, p.perception)
            self.separation_radii = np.full(p.n, p.separation_radius)

    def step(self) -> None:
        p = self.params
        delta = pairwise_deltas(self.positions, p.world_size, p.boundary == "wrap")
        distance = np.linalg.norm(delta, axis=-1)
        np.fill_diagonal(distance, np.inf)
        neighbours = distance < self.perceptions[:, None]
        close = distance < self.separation_radii[:, None]
        count = neighbours.sum(axis=1, keepdims=True)
        denom = np.maximum(count, 1)

        accel = np.zeros_like(self.velocities)
        if p.separation_weight:
            inverse = np.where(close, 1.0 / np.maximum(distance, 1e-12), 0.0)
            repel = -np.einsum("ij,ijk->ik", inverse, delta)
            accel += p.separation_weight * repel
        if p.alignment_weight:
            mean_velocity = (neighbours[:, :, None] * self.velocities[None, :, :]).sum(axis=1) / denom
            accel += p.alignment_weight * np.where(count > 0, mean_velocity - self.velocities, 0)
        if p.cohesion_weight:
            mean_delta = (neighbours[:, :, None] * delta).sum(axis=1) / denom
            accel += p.cohesion_weight * np.where(count > 0, mean_delta, 0)
        if p.target_weight and p.target is not None:
            target_delta = np.asarray(p.target) - self.positions
            if p.boundary == "wrap":
                size = np.asarray(p.world_size)
                target_delta = (target_delta + size / 2) % size - size / 2
            accel += p.target_weight * target_delta

        if p.wind is not None:
            # Wind is a ground-frame drift; steering is based on commanded velocity.
            wind = np.asarray(p.wind)
        else:
            wind = 0.0
        accel += self.rng.normal(0.0, p.noise, size=self.velocities.shape)
        norm = np.linalg.norm(accel, axis=1, keepdims=True)
        accel *= np.minimum(1.0, self.max_accelerations[:, None] / np.maximum(norm, 1e-12))

        old_speed = np.maximum(np.linalg.norm(self.velocities, axis=1, keepdims=True), 1e-12)
        velocity = self.velocities + accel * p.dt
        speed = np.linalg.norm(velocity, axis=1, keepdims=True)
        # Bound direction change to a finite turn rate, independent of speed.
        cosine = np.sum(self.velocities * velocity, axis=1, keepdims=True) / np.maximum(old_speed * speed, 1e-12)
        angle = np.arccos(np.clip(cosine, -1.0, 1.0))
        max_angle = self.max_turn_rates[:, None] * p.dt
        too_sharp = angle > max_angle
        if np.any(too_sharp):
            blended = self.velocities + (velocity - self.velocities) * (
                max_angle / np.maximum(angle, 1e-12)
            )
            velocity = np.where(too_sharp, blended, velocity)
        speed = np.maximum(np.linalg.norm(velocity, axis=1, keepdims=True), 1e-12)
        velocity *= np.clip(speed, self.min_speeds[:, None], self.max_speeds[:, None]) / speed
        self.velocities = velocity
        self.positions = self.positions + (self.velocities + wind) * p.dt
        self._apply_boundary()
        self.steps += 1

    def _apply_boundary(self) -> None:
        p = self.params
        size = np.asarray(p.world_size)
        if p.boundary == "wrap":
            self.positions %= size
        elif p.boundary == "reflect":
            # Repeated reflection handles a step that crosses more than one wall.
            folded = np.mod(self.positions, 2 * size)
            reflected = np.where(folded <= size, folded, 2 * size - folded)
            crossed = (self.positions < 0) | (self.positions > size)
            self.velocities[crossed] *= -1
            self.positions = reflected
        # "open" intentionally leaves escaped points outside the observation box.

    def metrics(self) -> dict[str, float]:
        speed = np.linalg.norm(self.velocities, axis=1)
        aligned = np.linalg.norm(self.velocities.sum(axis=0)) / max(float(speed.sum()), 1e-12)
        delta = pairwise_deltas(self.positions, self.params.world_size, self.params.boundary == "wrap")
        distance = np.linalg.norm(delta, axis=-1)
        np.fill_diagonal(distance, np.inf)
        nearest = distance.min(axis=1)
        inside = np.all((self.positions >= 0) & (self.positions <= np.asarray(self.params.world_size)), axis=1)
        return {
            "step": float(self.steps),
            "polarization": float(aligned),
            "mean_speed": float(speed.mean()),
            "mean_nearest_distance": float(nearest.mean()),
            "mean_neighbors": float((distance < self.perceptions[:, None]).sum(axis=1).mean()),
            "inside_fraction": float(inside.mean()),
        }
