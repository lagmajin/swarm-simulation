"""Dimension-independent point-agent flight models for insect-flight studies.

This is a deliberately low-dimensional kinematic model, not an aerodynamics
solver.  Interaction rules are optional hypotheses, rather than assumptions
about every flying insect.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np

from swarm_sim.cg_animation import deterministic_phase
from swarm_sim.species import FLY, MOSQUITO, assign_species


def _stable_norm(values: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute Euclidean norms without intermediate square overflow."""
    with np.errstate(over="ignore"):
        return np.hypot.reduce(np.abs(values), axis=axis)


def _stable_mean(values: np.ndarray) -> float:
    """Average finite distances without overflowing the intermediate sum."""
    scale = float(np.max(np.abs(values)))
    if scale == 0.0:
        return 0.0
    if not np.isfinite(scale):
        return float(np.mean(values))
    return float(np.mean(values / scale) * scale)


def _is_finite_number(value: int | float | np.integer | np.floating) -> bool:
    try:
        return bool(np.isfinite(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _unit_vectors(values: np.ndarray) -> np.ndarray:
    """Normalize vectors without overflowing their Euclidean norms."""
    component_scale = np.max(np.abs(values), axis=-1, keepdims=True)
    scaled = np.divide(
        values,
        component_scale,
        out=np.zeros_like(values),
        where=component_scale > 0.0,
    )
    scaled_norm = _stable_norm(scaled, axis=-1)[..., None]
    return np.divide(
        scaled,
        scaled_norm,
        out=np.zeros_like(scaled),
        where=scaled_norm > 0.0,
    )


def _waypoint_angle(speed: float, step: int, dt: float) -> float:
    """Compute an orbital phase modulo one turn without overflowing products."""
    if speed == 0 or step == 0:
        return 0.0
    cycles = (
        Fraction.from_float(float(speed))
        * int(step)
        * Fraction.from_float(float(dt))
        / Fraction.from_float(math.tau)
    ) % 1
    return float(cycles) * math.tau


def mean_spatial_spread(positions: np.ndarray, params: FlightParams) -> float:
    """Mean per-axis RMS spread, using circular coordinates for wrap worlds."""
    positions = np.asarray(positions, dtype=float)
    if (
        positions.ndim != 2
        or positions.shape[1] != params.dimensions
        or positions.shape[0] == 0
        or not np.all(np.isfinite(positions))
    ):
        raise ValueError(
            f"positions must be finite with non-empty shape (agents, {params.dimensions})"
        )
    if params.boundary == "wrap":
        size = np.asarray(params.world_size, dtype=float)
        wrapped = np.remainder(positions, size)
        angles = (wrapped / size) * math.tau
        center_angles = np.arctan2(
            np.sin(angles).mean(axis=0),
            np.cos(angles).mean(axis=0),
        )
        centers = (np.remainder(center_angles, math.tau) / math.tau) * size
        displacement = np.remainder(
            wrapped - centers + size / 2.0, size
        ) - size / 2.0
        scale = np.max(np.abs(displacement), axis=0)
        scaled = np.divide(
            displacement,
            scale,
            out=np.zeros_like(displacement),
            where=scale > 0.0,
        )
        spread = scale * np.sqrt(np.mean(scaled * scaled, axis=0))
    else:
        axis_scale = np.max(np.abs(positions), axis=0)
        scaled_positions = np.divide(
            positions,
            axis_scale,
            out=np.zeros_like(positions),
            where=axis_scale > 0.0,
        )
        with np.errstate(over="ignore"):
            spread = np.std(scaled_positions, axis=0) * axis_scale
    axis_scale = float(np.max(np.abs(spread)))
    if axis_scale == 0.0:
        return 0.0
    return float(np.mean(spread / axis_scale) * axis_scale)


def _mean_speed(velocities: np.ndarray) -> float:
    """Compute mean speed without overflowing individual vector norms."""
    if len(velocities) == 0:
        return 0.0
    scale = float(np.max(np.abs(velocities)))
    if scale == 0.0:
        return 0.0
    scaled = velocities / scale
    scaled_speeds = _stable_norm(scaled, axis=1)
    with np.errstate(over="ignore"):
        return float(np.mean(scaled_speeds) * scale)


@dataclass(frozen=True)
class FlightParams:
    """Parameters for 2D or 3D point-agent flight."""

    n: int = 120
    dimensions: int = 2
    world_size: tuple[float, ...] | None = None
    boundary: str = "reflect"
    perception: float = 8.0
    perception_scale: float = 1.0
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
    altitude_target: float | None = None
    altitude_weight: float = 0.0
    wind: tuple[float, ...] | None = None
    # "uniform" uses the scalar fields above for every agent (legacy
    # behaviour).  "mixed" assigns fly/mosquito archetypes deterministically
    # and uses their per-species flight parameters instead.
    species_mode: str = "uniform"
    mosquito_fraction: float = 0.35
    species_seed: int = 0
    # Optional predator: pursues the nearest prey; prey within
    # ``avoidance_radius`` receive an away-from-predator steering term.
    predator_enabled: bool = False
    predator_speed: float = 2.2
    predator_max_acceleration: float = 0.6
    avoidance_weight: float = 1.0
    avoidance_radius: float = 10.0
    # Optional leaders: a deterministic subset ignores follower attraction
    # and steers toward a moving waypoint; followers within their perception
    # radius steer toward their nearest leader.
    leader_enabled: bool = False
    leader_fraction: float = 0.05
    leader_seed: int = 7
    leader_follow_weight: float = 0.6
    leader_velocity_weight: float = 0.0
    leader_waypoint_weight: float = 0.3
    leader_waypoint_radius_fraction: float = 0.25
    leader_waypoint_speed: float = 0.2

    def __post_init__(self) -> None:
        for name in ("n", "dimensions", "species_seed", "leader_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
            if isinstance(value, np.integer):
                value = int(value)
                object.__setattr__(self, name, value)
            if name in {"species_seed", "leader_seed"} and value < 0:
                raise ValueError(f"{name} must be non-negative")
        for name in ("predator_enabled", "leader_enabled"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be a boolean")
        if self.dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        if self.n < 1:
            raise ValueError("n must be positive")

        if self.world_size is None:
            object.__setattr__(self, "world_size", (50.0,) * self.dimensions)
        if not isinstance(self.world_size, (tuple, list, np.ndarray)):
            raise ValueError("world_size must be a sequence of numeric values")
        if isinstance(self.world_size, np.ndarray) and self.world_size.ndim != 1:
            raise ValueError("world_size must be a one-dimensional sequence")
        if not isinstance(self.world_size, tuple):
            object.__setattr__(self, "world_size", tuple(self.world_size))
        if len(self.world_size) != self.dimensions:
            raise ValueError("world_size must contain one positive value per dimension")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            for value in self.world_size
        ):
            raise ValueError("world_size values must be numeric")
        if any(not _is_finite_number(value) for value in self.world_size):
            raise ValueError("world_size values must be finite")
        if any(value <= 0 for value in self.world_size):
            raise ValueError("world_size must contain one positive value per dimension")

        for name in ("target", "wind"):
            vector = getattr(self, name)
            if vector is not None and not isinstance(vector, (tuple, list, np.ndarray)):
                raise ValueError(f"{name} must be a sequence of numeric values")
            if isinstance(vector, np.ndarray) and vector.ndim != 1:
                raise ValueError(f"{name} must be a one-dimensional sequence")
            if vector is not None and not isinstance(vector, tuple):
                object.__setattr__(self, name, tuple(vector))
                vector = getattr(self, name)
            if vector is not None and len(vector) != self.dimensions:
                raise ValueError(f"{name} must contain one value per dimension")
            if vector is not None and any(isinstance(value, bool) for value in vector):
                raise ValueError(f"{name} values must be numeric, not boolean")
            if vector is not None and any(
                not isinstance(value, (int, float, np.integer, np.floating))
                for value in vector
            ):
                raise ValueError(f"{name} values must be numeric")
            if vector is not None and any(
                not _is_finite_number(value) for value in vector
            ):
                raise ValueError(f"{name} values must be finite")

        if self.altitude_target is not None:
            if isinstance(self.altitude_target, bool) or not isinstance(
                self.altitude_target, (int, float, np.integer, np.floating)
            ):
                raise ValueError("altitude_target must be numeric")
            if not _is_finite_number(self.altitude_target):
                raise ValueError("altitude_target must be finite")
            if self.dimensions != 3:
                raise ValueError("altitude_target requires a 3D simulation")

        for name, value in self.__dict__.items():
            if name in {"world_size", "target", "altitude_target", "wind"}:
                continue
            if name in {"boundary", "species_mode", "predator_enabled", "leader_enabled"}:
                continue
            if isinstance(value, bool) and name not in {"predator_enabled", "leader_enabled"}:
                raise ValueError(f"{name} must be numeric, not boolean")
            if not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"{name} must be numeric")
            if not _is_finite_number(value):
                raise ValueError(f"{name} must be finite")
        if not isinstance(self.boundary, str) or self.boundary not in {
            "reflect",
            "wrap",
            "open",
        }:
            raise ValueError("boundary must be 'reflect', 'wrap', or 'open'")
        if self.perception <= 0 or self.separation_radius <= 0:
            raise ValueError("perception and separation_radius must be positive")
        if self.perception_scale <= 0:
            raise ValueError("perception_scale must be positive")
        if not 0 <= self.min_speed <= self.max_speed:
            raise ValueError("require 0 <= min_speed <= max_speed")
        if self.max_acceleration <= 0 or self.max_turn_rate <= 0 or self.dt <= 0:
            raise ValueError("acceleration, turn rate and dt must be positive")
        if self.noise < 0:
            raise ValueError("noise must be non-negative")
        if any(
            weight < 0
            for weight in (
                self.separation_weight,
                self.alignment_weight,
                self.cohesion_weight,
                self.target_weight,
                self.altitude_weight,
            )
        ):
            raise ValueError("steering weights must be non-negative")
        if self.altitude_weight > 0 and self.altitude_target is None:
            raise ValueError("altitude_weight requires altitude_target")
        if not isinstance(self.species_mode, str) or self.species_mode not in {
            "uniform",
            "mixed",
        }:
            raise ValueError("species_mode must be 'uniform' or 'mixed'")
        base_perception = (
            max(FLY.perception, MOSQUITO.perception)
            if self.species_mode == "mixed"
            else self.perception
        )
        if self.perception_scale > np.finfo(float).max / base_perception:
            raise ValueError("scaled perception must be finite")
        if not 0.0 <= self.mosquito_fraction <= 1.0:
            raise ValueError("mosquito_fraction must be in [0, 1]")
        if self.predator_speed <= 0 or self.predator_max_acceleration <= 0:
            raise ValueError("predator speed and acceleration must be positive")
        if self.avoidance_radius <= 0 or self.avoidance_weight < 0:
            raise ValueError("avoidance radius must be positive and weight non-negative")
        if not 0.0 <= self.leader_fraction <= 1.0:
            raise ValueError("leader_fraction must be in [0, 1]")
        if (
            self.leader_follow_weight < 0
            or self.leader_waypoint_weight < 0
            or self.leader_velocity_weight < 0
        ):
            raise ValueError("leader weights must be non-negative")
        if not 0.0 < self.leader_waypoint_radius_fraction <= 1.0:
            raise ValueError("leader_waypoint_radius_fraction must be in (0, 1]")
        if self.leader_waypoint_speed < 0:
            raise ValueError("leader_waypoint_speed must be non-negative")


def pairwise_deltas(positions: np.ndarray, world_size: tuple[float, ...], wrap: bool) -> np.ndarray:
    """Return displacement ``j - i`` for all pairs, optionally shortest-wrap.

    Positions must have shape ``(agents, dimensions)``. Wrapped distances
    require one finite, positive world length per coordinate.
    """
    if not isinstance(wrap, (bool, np.bool_)):
        raise ValueError("wrap must be a boolean")
    try:
        positions = np.asarray(positions, dtype=float)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(
            "positions must contain finite numeric coordinates"
        ) from error
    if positions.ndim != 2 or positions.shape[1] == 0:
        raise ValueError("positions must have shape (agents, dimensions)")
    if not np.all(np.isfinite(positions)):
        raise ValueError("positions must contain only finite values")
    if wrap:
        if isinstance(world_size, (tuple, list, np.ndarray)) and any(
            isinstance(value, (bool, np.bool_)) for value in world_size
        ):
            raise ValueError("world_size values must be finite and positive")
        try:
            size = np.asarray(world_size, dtype=float)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError(
                "world_size values must be finite and positive"
            ) from error
        if size.shape != (positions.shape[1],):
            raise ValueError(
                f"world_size must contain {positions.shape[1]} values for wrapped positions"
            )
        if not np.all(np.isfinite(size)) or np.any(size <= 0):
            raise ValueError("world_size values must be finite and positive")
        wrapped = np.remainder(positions, size)
        with np.errstate(over="ignore", invalid="ignore"):
            delta = wrapped[None, :, :] - wrapped[:, None, :]
        delta = np.remainder(delta, size)
        half = size / 2
        indices = np.arange(len(positions))
        tie_direction = np.where(
            indices[None, :] > indices[:, None], 1.0, -1.0
        )[:, :, None]
        result = np.where(
            delta == half,
            half * tie_direction,
            np.where(delta > half, delta - size, delta),
        )
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            result = positions[None, :, :] - positions[:, None, :]
    if not np.all(np.isfinite(result)):
        raise ValueError("pairwise displacement is not representable as finite values")
    return result


class FlightSimulation:
    """Reproducible kinematic point-agent flight simulation."""

    def __init__(self, params: FlightParams | None = None, seed: int | None = None) -> None:
        if params is not None and not isinstance(params, FlightParams):
            raise ValueError("params must be a FlightParams instance or None")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, (int, np.integer))
        ):
            raise ValueError("seed must be an integer or None")
        if seed is not None and seed < 0:
            raise ValueError("seed must be non-negative")
        self.params = params or FlightParams()
        self.rng = np.random.default_rng(seed)
        self.seed = int(seed) if seed is not None else None
        self.steps = 0
        self.wall_flips_last_step = 0
        self._prev_velocities: np.ndarray | None = None
        p = self.params
        size = np.asarray(p.world_size)
        self.positions = self.rng.uniform(0.05 * size, 0.95 * size, size=(p.n, p.dimensions))
        directions = self.rng.normal(size=(p.n, p.dimensions))
        directions /= np.maximum(_stable_norm(directions, axis=1)[:, None], 1e-12)
        speeds = self.rng.uniform(p.min_speed, p.max_speed, size=(p.n, 1))
        self.velocities = directions * speeds
        self.agent_ids = np.arange(p.n, dtype=np.int64)
        self._init_species_parameters()
        self._init_leader_parameters()
        if p.predator_enabled:
            start = 0.15 * np.asarray(p.world_size, dtype=float)
            centre = 0.5 * np.asarray(p.world_size, dtype=float)
            heading = centre - start
            heading /= max(float(_stable_norm(heading)), 1e-12)
            self.predator_positions = start.reshape(1, -1)
            self.predator_velocities = (heading * (0.8 * p.predator_speed)).reshape(1, -1)
        else:
            self.predator_positions = np.empty((0, p.dimensions))
            self.predator_velocities = np.empty((0, p.dimensions))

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
            speed = np.maximum(_stable_norm(self.velocities, axis=1)[:, None], 1e-12)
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
        self.perceptions = self.perceptions * p.perception_scale

    def _init_leader_parameters(self) -> None:
        p = self.params
        if p.leader_enabled:
            phases = np.array(
                [
                    deterministic_phase(i, p.leader_seed) / (2.0 * np.pi)
                    for i in range(p.n)
                ]
            )
            self.leader_mask = phases < p.leader_fraction
            self.agent_roles = [
                "leader" if is_leader else "follower" for is_leader in self.leader_mask
            ]
        else:
            self.leader_mask = np.zeros(p.n, dtype=bool)
            self.agent_roles = ["none"] * p.n

    def remove_leaders(self) -> None:
        """Disable leader influence mid-run (for recovery experiments).

        Former leaders keep a distinct ``removed_leader`` role so callers can
        still track alignment toward them after removal.
        """
        self._validate_leader_mask()
        self.agent_roles = [
            "removed_leader" if role == "leader" else role for role in self.agent_roles
        ]
        self.leader_mask[:] = False

    def _validate_leader_mask(self) -> None:
        expected_shape = (self.params.n,)
        if (
            not isinstance(self.leader_mask, np.ndarray)
            or self.leader_mask.shape != expected_shape
            or self.leader_mask.dtype != np.bool_
        ):
            raise ValueError(
                f"leader_mask must be a boolean array with shape {expected_shape}"
            )

    def _leader_waypoint(self, step: int | None = None) -> np.ndarray:
        """Moving waypoint followed by leaders: an orbit around the centre."""
        p = self.params
        size = np.asarray(p.world_size, dtype=float)
        centre = size / 2.0
        radius = p.leader_waypoint_radius_fraction * min(size[0], size[1])
        angle = _waypoint_angle(
            p.leader_waypoint_speed,
            self.steps if step is None else step,
            p.dt,
        )
        waypoint = centre.copy()
        waypoint[0] = centre[0] + radius * np.cos(angle)
        waypoint[1] = centre[1] + radius * np.sin(angle)
        if p.dimensions == 3:
            waypoint[2] = centre[2] + 0.15 * size[2] * np.sin(0.7 * angle)
        return waypoint

    def step(self) -> None:
        """Advance one step, rolling back state and RNG if it cannot complete."""
        positions = copy.deepcopy(self.positions)
        velocities = copy.deepcopy(self.velocities)
        previous_velocities = copy.deepcopy(self._prev_velocities)
        predator_positions = (
            copy.deepcopy(self.predator_positions)
            if self.params.predator_enabled
            else None
        )
        predator_velocities = (
            copy.deepcopy(self.predator_velocities)
            if self.params.predator_enabled
            else None
        )
        rng_state = copy.deepcopy(self.rng.bit_generator.state)
        steps = self.steps
        wall_flips_last_step = self.wall_flips_last_step
        try:
            self._step_once()
            for name in ("positions", "velocities"):
                state = getattr(self, name)
                if not np.all(np.isfinite(state)):
                    raise ValueError(f"step would produce non-finite {name}")
            if self.params.predator_enabled:
                for name in ("predator_positions", "predator_velocities"):
                    state = getattr(self, name)
                    if not np.all(np.isfinite(state)):
                        raise ValueError(f"step would produce non-finite {name}")
        except Exception:
            self.positions = positions
            self.velocities = velocities
            self._prev_velocities = previous_velocities
            if self.params.predator_enabled:
                self.predator_positions = predator_positions
                self.predator_velocities = predator_velocities
            self.rng.bit_generator.state = rng_state
            self.steps = steps
            self.wall_flips_last_step = wall_flips_last_step
            raise

    def _step_once(self) -> None:
        p = self.params
        expected_shape = (p.n, p.dimensions)
        for name in ("positions", "velocities"):
            state = getattr(self, name)
            if not isinstance(state, np.ndarray) or state.shape != expected_shape:
                raise ValueError(f"{name} must have shape {expected_shape}")
            try:
                finite = np.all(np.isfinite(state))
            except TypeError:
                finite = False
            if not finite:
                raise ValueError(f"{name} must contain only finite values")
        if p.predator_enabled:
            predator_shape = (1, p.dimensions)
            for name in ("predator_positions", "predator_velocities"):
                state = getattr(self, name)
                if not isinstance(state, np.ndarray) or state.shape != predator_shape:
                    raise ValueError(f"{name} must have shape {predator_shape}")
                try:
                    finite = np.all(np.isfinite(state))
                except TypeError:
                    finite = False
                if not finite:
                    raise ValueError(f"{name} must contain only finite values")
        self._validate_leader_mask()
        self.wall_flips_last_step = 0
        self._prev_velocities = self.velocities.copy()
        delta = pairwise_deltas(self.positions, p.world_size, p.boundary == "wrap")
        distance = _stable_norm(delta, axis=-1)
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
        if p.altitude_target is not None and p.altitude_weight:
            altitude_delta = p.altitude_target - self.positions[:, 2]
            if p.boundary == "wrap":
                altitude_size = p.world_size[2]
                altitude_delta = (
                    altitude_delta + altitude_size / 2
                ) % altitude_size - altitude_size / 2
            accel[:, 2] += p.altitude_weight * altitude_delta

        if p.predator_enabled:
            relative = self.predator_positions[0] - self.positions
            if p.boundary == "wrap":
                size = np.asarray(p.world_size, dtype=float)
                relative = (relative + size / 2) % size - size / 2
            distance_to_predator = np.maximum(_stable_norm(relative, axis=1)[:, None], 1e-12)
            falloff = np.clip(1.0 - distance_to_predator / p.avoidance_radius, 0.0, None)
            accel += p.avoidance_weight * falloff * (-relative / distance_to_predator)

        if p.leader_enabled and self.leader_mask.any():
            leader_positions = self.positions[self.leader_mask]
            relative_to_leader = leader_positions[None, :, :] - self.positions[:, None, :]
            if p.boundary == "wrap":
                size = np.asarray(p.world_size, dtype=float)
                relative_to_leader = (
                    relative_to_leader + size / 2
                ) % size - size / 2
            dist_to_leader = _stable_norm(relative_to_leader, axis=-1)
            nearest_index = np.argmin(dist_to_leader, axis=1, keepdims=True)
            nearest_delta = np.take_along_axis(
                relative_to_leader, nearest_index[:, :, None], axis=1
            )[:, 0, :]
            nearest_distance = np.take_along_axis(
                dist_to_leader, nearest_index, axis=1
            )[:, 0]
            unit = nearest_delta / np.maximum(nearest_distance[:, None], 1e-12)
            falloff = np.clip(
                1.0 - nearest_distance / self.perceptions, 0.0, None
            )[:, None]
            follower_term = p.leader_follow_weight * falloff * unit
            accel += np.where(self.leader_mask[:, None], 0.0, follower_term)
            if p.leader_velocity_weight > 0:
                nearest_leader_velocity = self.velocities[self.leader_mask][
                    nearest_index[:, 0]
                ]
                velocity_term = (
                    p.leader_velocity_weight
                    * falloff
                    * (nearest_leader_velocity - self.velocities)
                )
                accel += np.where(self.leader_mask[:, None], 0.0, velocity_term)
            waypoint_delta = self._leader_waypoint() - self.positions
            if p.boundary == "wrap":
                size = np.asarray(p.world_size, dtype=float)
                waypoint_delta = (waypoint_delta + size / 2) % size - size / 2
            waypoint_term = p.leader_waypoint_weight * waypoint_delta
            accel += np.where(self.leader_mask[:, None], waypoint_term, 0.0)

        if p.wind is not None:
            # Wind is a ground-frame drift; steering is based on commanded velocity.
            wind = np.asarray(p.wind)
        else:
            wind = 0.0
        accel += self.rng.normal(0.0, p.noise, size=self.velocities.shape)
        norm = _stable_norm(accel, axis=1)[:, None]
        accel *= np.minimum(1.0, self.max_accelerations[:, None] / np.maximum(norm, 1e-12))

        velocity = self.velocities + accel * p.dt
        # Bound direction change to a finite turn rate, independent of speed.
        old_heading = _unit_vectors(self.velocities)
        new_heading = _unit_vectors(velocity)
        cosine = np.sum(old_heading * new_heading, axis=1, keepdims=True)
        angle = np.arccos(np.clip(cosine, -1.0, 1.0))
        max_angle = self.max_turn_rates[:, None] * p.dt
        too_sharp = angle > max_angle
        if np.any(too_sharp):
            blended = self.velocities + (velocity - self.velocities) * (
                max_angle / np.maximum(angle, 1e-12)
            )
            velocity = np.where(too_sharp, blended, velocity)
        speed = _stable_norm(velocity, axis=1)
        direction = _unit_vectors(velocity)
        stationary = speed == 0.0
        needs_heading = stationary & (self.min_speeds > 0.0)
        if np.any(needs_heading):
            random_directions = self.rng.normal(
                size=(int(needs_heading.sum()), p.dimensions)
            )
            direction[needs_heading] = _unit_vectors(random_directions)
        target_speed = np.clip(speed, self.min_speeds, self.max_speeds)
        self.velocities = direction * target_speed[:, None]
        with np.errstate(over="ignore", invalid="ignore"):
            self.positions = self.positions + (self.velocities + wind) * p.dt
        self._apply_boundary()
        if p.predator_enabled:
            self._step_predator()
        self.steps += 1

    def _step_predator(self) -> None:
        """Move the predator toward its nearest prey (greedy pursuit)."""
        p = self.params
        relative = self.positions - self.predator_positions
        if p.boundary == "wrap":
            size = np.asarray(p.world_size, dtype=float)
            relative = (relative + size / 2) % size - size / 2
        nearest = int(np.argmin(_stable_norm(relative, axis=1)))
        direction = relative[nearest]
        desired = _unit_vectors(direction[None, :])[0] * p.predator_speed
        steering = desired - self.predator_velocities[0]
        steering_norm = float(_stable_norm(steering))
        if steering_norm > p.predator_max_acceleration:
            accel = (
                _unit_vectors(steering[None, :])[0] * p.predator_max_acceleration
            )
        else:
            accel = steering
        velocity = self.predator_velocities[0] + accel * p.dt
        speed = float(_stable_norm(velocity))
        if speed > p.predator_speed:
            velocity = _unit_vectors(velocity[None, :])[0] * p.predator_speed
        self.predator_velocities = velocity.reshape(1, -1)
        self.predator_positions = self.predator_positions + self.predator_velocities * p.dt
        self._apply_boundary_to(
            self.predator_positions, self.predator_velocities, count_collisions=False
        )

    def _apply_boundary(self) -> None:
        self._apply_boundary_to(self.positions, self.velocities)

    def _apply_boundary_to(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        *,
        count_collisions: bool = True,
    ) -> None:
        if len(positions) == 0:
            return
        p = self.params
        size = np.asarray(p.world_size)
        if p.boundary == "wrap":
            positions %= size
        elif p.boundary == "reflect":
            # Repeated reflection handles a step that crosses more than one wall.
            crossed = (positions < 0) | (positions > size)
            reflected = np.empty_like(positions)
            flipped = np.zeros_like(positions, dtype=bool)
            regular_axes = size <= np.finfo(float).max / 2.0
            if np.any(regular_axes):
                regular_size = size[regular_axes]
                period = 2.0 * regular_size
                folded = np.mod(positions[:, regular_axes], period)
                reflected[:, regular_axes] = np.where(
                    folded <= regular_size, folded, period - folded
                )
                crossed_regular = crossed[:, regular_axes]
                flipped[:, regular_axes] = (folded > regular_size) | (
                    crossed_regular & (folded == regular_size)
                )
            large_axes = ~regular_axes
            if np.any(large_axes):
                large_size = size[large_axes]
                coordinate = positions[:, large_axes]
                below = coordinate < 0.0
                above = coordinate > large_size
                below_distance = np.abs(coordinate)
                below_remainder = np.zeros_like(coordinate)
                np.subtract(
                    below_distance,
                    large_size,
                    out=below_remainder,
                    where=below & (below_distance > large_size),
                )
                above_distance = np.zeros_like(coordinate)
                np.subtract(
                    coordinate,
                    large_size,
                    out=above_distance,
                    where=above,
                )
                reflected[:, large_axes] = np.where(
                    below,
                    np.where(
                        below_distance <= large_size,
                        below_distance,
                        large_size - below_remainder,
                    ),
                    np.where(
                        above,
                        large_size - above_distance,
                        coordinate,
                    ),
                )
                flipped[:, large_axes] = above | (
                    below & (below_distance <= large_size)
                )
            velocities[flipped] *= -1
            if count_collisions:
                self.wall_flips_last_step += int(
                    np.count_nonzero(np.any(crossed, axis=1))
                )
            positions[:] = reflected
        # "open" intentionally leaves escaped points outside the observation box.

    def metrics(self) -> dict[str, float]:
        expected_shape = (self.params.n, self.params.dimensions)
        for name in ("positions", "velocities"):
            state = getattr(self, name)
            if not isinstance(state, np.ndarray) or state.shape != expected_shape:
                raise ValueError(f"{name} must have shape {expected_shape}")
            try:
                finite = np.all(np.isfinite(state))
            except TypeError:
                finite = False
            if not finite:
                raise ValueError(f"{name} must contain only finite values")
        if self.params.predator_enabled:
            predator_shape = (1, self.params.dimensions)
            for name in ("predator_positions", "predator_velocities"):
                state = getattr(self, name)
                if not isinstance(state, np.ndarray) or state.shape != predator_shape:
                    raise ValueError(f"{name} must have shape {predator_shape}")
                try:
                    finite = np.all(np.isfinite(state))
                except TypeError:
                    finite = False
                if not finite:
                    raise ValueError(f"{name} must contain only finite values")
        self._validate_leader_mask()

        headings = _unit_vectors(self.velocities)
        aligned = float(_stable_norm(headings.mean(axis=0)))
        mean_speed = _mean_speed(self.velocities)
        delta = pairwise_deltas(self.positions, self.params.world_size, self.params.boundary == "wrap")
        distance = _stable_norm(delta, axis=-1)
        np.fill_diagonal(distance, np.inf)
        nearest = distance.min(axis=1)
        if distance.shape[0] == 1:
            mean_nearest_distance = float("nan")
        else:
            mean_nearest_distance = _stable_mean(nearest)
        inside = np.all((self.positions >= 0) & (self.positions <= np.asarray(self.params.world_size)), axis=1)
        if self.params.predator_enabled:
            relative = self.predator_positions[0] - self.positions
            if self.params.boundary == "wrap":
                world_size = np.asarray(self.params.world_size, dtype=float)
                relative = (relative + world_size / 2) % world_size - world_size / 2
            predator_distance = _stable_norm(relative, axis=1)
            predator_mean = _stable_mean(predator_distance)
            predator_min = float(predator_distance.min())
            within_avoidance = float((predator_distance < self.params.avoidance_radius).mean())
        else:
            predator_mean = predator_min = within_avoidance = float("nan")
        leader_count = float(self.leader_mask.sum())
        if self.params.leader_enabled and self.leader_mask.any() and (~self.leader_mask).any():
            leader_positions = self.positions[self.leader_mask]
            relative_to_leader = leader_positions[None, :, :] - self.positions[:, None, :]
            if self.params.boundary == "wrap":
                world_size = np.asarray(self.params.world_size, dtype=float)
                relative_to_leader = (
                    relative_to_leader + world_size / 2
                ) % world_size - world_size / 2
            leader_nearest = _stable_norm(relative_to_leader, axis=-1).min(axis=1)
            follower_nearest = leader_nearest[~self.leader_mask]
            leader_distance_mean = _stable_mean(follower_nearest)
            leader_reach_fraction = float(
                (
                    follower_nearest
                    < self.perceptions[~self.leader_mask]
                ).mean()
            )
            # Velocity alignment replaces centroid-to-waypoint distance,
            # which is insensitive when the waypoint orbits the centre.
            nearest_leader_index = np.argmin(
                _stable_norm(relative_to_leader, axis=-1), axis=1
            )
            leader_velocities = self.velocities[self.leader_mask]
            nearest_leader_velocities = leader_velocities[nearest_leader_index]
            follower_velocities = self.velocities[~self.leader_mask]
            nearest_follower_leader_velocities = nearest_leader_velocities[
                ~self.leader_mask
            ]

            def _alignment(first: np.ndarray, second: np.ndarray) -> float:
                dots = np.sum(_unit_vectors(first) * _unit_vectors(second), axis=1)
                return float(dots.mean())

            follower_leader_alignment = _alignment(
                follower_velocities, nearest_follower_leader_velocities
            )
            waypoint_velocity = self._leader_waypoint(self.steps + 1) - self._leader_waypoint()
            if self.params.boundary == "wrap":
                world_size = np.asarray(self.params.world_size, dtype=float)
                waypoint_velocity = (
                    waypoint_velocity + world_size / 2.0
                ) % world_size - world_size / 2.0
            if _stable_norm(waypoint_velocity) > 1e-12:
                repeated = np.repeat(waypoint_velocity[None, :], len(follower_velocities), axis=0)
                follower_waypoint_alignment = _alignment(follower_velocities, repeated)
            else:
                follower_waypoint_alignment = float("nan")
        else:
            leader_distance_mean = leader_reach_fraction = float("nan")
            follower_leader_alignment = follower_waypoint_alignment = float("nan")
        if self._prev_velocities is None or len(self._prev_velocities) != len(self.velocities):
            velocity_persistence = float("nan")
        else:
            current_headings = _unit_vectors(self.velocities)
            previous_headings = _unit_vectors(self._prev_velocities)
            current_moving = _stable_norm(self.velocities, axis=1) > 1e-12
            previous_moving = _stable_norm(self._prev_velocities, axis=1) > 1e-12
            current_headings[~current_moving] = 0.0
            previous_headings[~previous_moving] = 0.0
            cosines = np.sum(current_headings * previous_headings, axis=1)
            velocity_persistence = float(np.clip(cosines, -1.0, 1.0).mean())
        return {
            "step": float(self.steps),
            "wall_collision_rate": float(self.wall_flips_last_step / max(len(self.velocities), 1)),
            "velocity_persistence": velocity_persistence,
            "predator_distance_mean": predator_mean,
            "predator_distance_min": predator_min,
            "within_avoidance_fraction": within_avoidance,
            "leader_count": leader_count,
            "leader_distance_mean": leader_distance_mean,
            "leader_reach_fraction": leader_reach_fraction,
            "follower_leader_velocity_alignment": follower_leader_alignment,
            "follower_waypoint_velocity_alignment": follower_waypoint_alignment,
            "polarization": float(aligned),
            "mean_speed": mean_speed,
            "mean_nearest_distance": mean_nearest_distance,
            "mean_neighbors": float((distance < self.perceptions[:, None]).sum(axis=1).mean()),
            "inside_fraction": float(inside.mean()),
        }
