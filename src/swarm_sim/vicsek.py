#!/usr/bin/env python
"""Minimal Vicsek alignment-and-noise model on a 2D periodic box.

Vicsek (1995) is the canonical minimal model of flocking as a noise-driven
phase transition: constant-speed self-propelled particles copy the mean
heading of every neighbour within a fixed radius and add angular noise, while
positions wrap on a torus.  It is deliberately separate from the Reynolds
Boids model (``swarm_sim.boids``), which adds separation, cohesion and variable
speed; this module is the smallest testable alignment-plus-noise core.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VicsekParams:
    """Parameters for the 2D Vicsek model (arbitrary simulation units)."""

    n: int = 300
    width: float = 100.0
    height: float = 100.0
    speed: float = 1.0
    radius: float = 5.0
    noise: float = 0.5
    dt: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.n, bool) or not isinstance(
            self.n, (int, np.integer)
        ):
            raise ValueError("n must be a positive integer")
        if self.n < 1:
            raise ValueError("n must be a positive integer")
        for name in ("width", "height", "speed", "radius", "dt"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"{name} must be a finite positive number")
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
        if isinstance(self.noise, bool) or not isinstance(
            self.noise, (int, float, np.integer, np.floating)
        ):
            raise ValueError("noise must be a finite non-negative number")
        if not np.isfinite(self.noise) or self.noise < 0:
            raise ValueError("noise must be a finite non-negative number")


class VicsekSimulation:
    """Reproducible stateful Vicsek simulation."""

    def __init__(
        self,
        params: VicsekParams | None = None,
        seed: int | None = None,
    ) -> None:
        if params is not None and not isinstance(params, VicsekParams):
            raise ValueError("params must be a VicsekParams instance or None")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
        ):
            raise ValueError("seed must be an integer or None")
        if seed is not None and seed < 0:
            raise ValueError("seed must be non-negative")
        self.params = params if params is not None else VicsekParams()
        self.rng = np.random.default_rng(seed)
        self.steps = 0
        p = self.params
        self.positions = self.rng.uniform(0.0, (p.width, p.height), size=(p.n, 2))
        angles = self.rng.uniform(0.0, 2.0 * np.pi, size=p.n)
        self.velocities = np.column_stack([np.cos(angles), np.sin(angles)]) * p.speed

    @property
    def order_parameter(self) -> float:
        """Polarization ``|mean unit heading|`` in ``[0, 1]`` (1 = aligned)."""
        speed = np.maximum(
            np.linalg.norm(self.velocities, axis=1, keepdims=True), 1e-12
        )
        unit = self.velocities / speed
        return float(np.linalg.norm(unit.mean(axis=0)))

    def step(self) -> None:
        """Advance every particle by one synchronous Vicsek update."""
        p = self.params
        size = np.array([p.width, p.height], dtype=float)

        # Shortest torus displacement j - i, shape (N, N, 2); self is (0, 0).
        delta = self.positions[None, :, :] - self.positions[:, None, :]
        delta = (delta + size / 2.0) % size - size / 2.0
        distances = np.linalg.norm(delta, axis=-1)
        neighbours = distances <= p.radius

        speed = np.maximum(np.linalg.norm(self.velocities, axis=1), 1e-12)
        headings = self.velocities / speed[:, None]  # unit velocity directions

        # Circular mean of neighbour headings via mean sin/cos (wraps at +/-pi).
        sin_sum = (neighbours * headings[None, :, 1]).sum(axis=1)
        cos_sum = (neighbours * headings[None, :, 0]).sum(axis=1)
        mean_heading = np.arctan2(sin_sum, cos_sum)

        if p.noise > 0:
            perturbation = self.rng.uniform(
                -p.noise / 2.0, p.noise / 2.0, size=p.n
            )
        else:
            perturbation = 0.0
        new_angles = mean_heading + perturbation

        directions = np.column_stack([np.cos(new_angles), np.sin(new_angles)])
        self.velocities = directions * p.speed
        self.positions = (self.positions + self.velocities * p.dt) % size
        self.steps += 1
