"""Stylised species archetypes for flight simulation and CG rendering.

These profiles describe *hypothesis archetypes* (a stout, fast, agile
fly-like insect versus a slender, slow mosquito-like insect), not measured
entomology.  Visual fields affect proportions, colours and wing motion;
flight fields (speed, acceleration, turn rate, perception) are used by the
point-flight simulation when ``species_mode="mixed"``.  Both sets of values
are uncalibrated starting hypotheses for experiments, not measurements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from swarm_sim.cg_animation import deterministic_phase


def _is_finite_number(value: int | float | np.integer | np.floating) -> bool:
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


@dataclass(frozen=True)
class SpeciesProfile:
    """Visual proportions and animation parameters for one insect archetype."""

    name: str
    body_scale: float
    thorax_radii: tuple[float, float, float]
    abdomen_length: float
    abdomen_radius: float
    head_radii: tuple[float, float, float]
    head_x: float
    eye_radii: tuple[float, float, float]
    eye_offset: tuple[float, float, float]  # x, |y|, z in body-local units
    wing_span: float
    wing_chord: float
    leg_length: float
    leg_hip_y: float
    antenna_length: float
    flap_frequency_hz: float
    flap_amplitude: float
    flap_base_angle: float
    body_color: tuple[float, float, float]
    abdomen_color: tuple[float, float, float]
    eye_color: tuple[float, float, float]
    wing_color: tuple[float, float, float]
    wing_alpha: float
    # Procedural texture hypotheses (rendering only): transverse abdomen
    # banding and longitudinal thorax stripes.
    abdomen_band_color: tuple[float, float, float]
    abdomen_band_scale: float
    thorax_stripe_color: tuple[float, float, float]
    thorax_stripe_scale: float
    # Flight-simulation hypotheses (arbitrary simulation units).
    min_speed: float
    max_speed: float
    max_acceleration: float
    max_turn_rate: float
    perception: float
    separation_radius: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("species name must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())
        color_fields = (
            "body_color",
            "abdomen_color",
            "eye_color",
            "wing_color",
            "abdomen_band_color",
            "thorax_stripe_color",
        )
        vector_fields = (
            "thorax_radii",
            "head_radii",
            "eye_radii",
            "eye_offset",
            *color_fields,
        )
        for name in vector_fields:
            value = getattr(self, name)
            if isinstance(value, list):
                object.__setattr__(self, name, tuple(value))
        for name, value in self.__dict__.items():
            if name == "name":
                continue
            if isinstance(value, bool):
                raise ValueError(f"{name} must be numeric, not boolean")
            if isinstance(value, (int, float, np.integer, np.floating)):
                if not _is_finite_number(value):
                    raise ValueError(f"{name} must be finite")
            elif isinstance(value, (tuple, list)):
                if any(
                    isinstance(component, bool)
                    or not isinstance(
                        component, (int, float, np.integer, np.floating)
                    )
                    for component in value
                ):
                    raise ValueError(f"{name} must contain only numeric values")
                if any(not _is_finite_number(component) for component in value):
                    raise ValueError(f"{name} values must be finite")
            else:
                raise ValueError(f"{name} must be numeric")
        for name in vector_fields:
            value = getattr(self, name)
            if not isinstance(value, (tuple, list)) or len(value) != 3:
                raise ValueError(f"{name} must contain exactly three values")
        for name in color_fields:
            color = getattr(self, name)
            if any(not 0.0 <= component <= 1.0 for component in color):
                raise ValueError(f"{name} must contain three channels in [0, 1]")

        positive = (
            self.body_scale,
            self.abdomen_length,
            self.abdomen_radius,
            self.wing_span,
            self.wing_chord,
            self.leg_length,
            self.antenna_length,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("species dimensions and scales must be positive")
        for radii in (self.thorax_radii, self.head_radii, self.eye_radii):
            if len(radii) != 3 or any(value <= 0 for value in radii):
                raise ValueError("body radii must be three positive values")
        if not 0.0 < self.wing_alpha <= 1.0:
            raise ValueError("wing_alpha must be in (0, 1]")
        if self.flap_frequency_hz < 0 or self.flap_amplitude < 0:
            raise ValueError("flap frequency and amplitude must be non-negative")
        flight_positive = (
            self.min_speed,
            self.max_speed,
            self.max_acceleration,
            self.max_turn_rate,
            self.perception,
            self.separation_radius,
        )
        if any(value <= 0 for value in flight_positive):
            raise ValueError("flight parameters must be positive")
        if self.min_speed > self.max_speed:
            raise ValueError("min_speed must not exceed max_speed")
        if self.abdomen_band_scale <= 0 or self.thorax_stripe_scale <= 0:
            raise ValueError("texture band scales must be positive")


FLY = SpeciesProfile(
    name="fly",
    body_scale=1.0,
    thorax_radii=(0.24, 0.12, 0.12),
    abdomen_length=0.38,
    abdomen_radius=0.11,
    head_radii=(0.10, 0.105, 0.10),
    head_x=0.24,
    eye_radii=(0.045, 0.04, 0.05),
    eye_offset=(0.30, 0.06, 0.04),
    wing_span=0.78,
    wing_chord=1.15,
    leg_length=0.9,
    leg_hip_y=0.10,
    antenna_length=0.8,
    flap_frequency_hz=6.0,
    flap_amplitude=0.65,
    flap_base_angle=0.20,
    body_color=(0.09, 0.08, 0.07),
    abdomen_color=(0.14, 0.12, 0.09),
    eye_color=(0.25, 0.05, 0.03),
    wing_color=(0.45, 0.50, 0.55),
    wing_alpha=0.32,
    abdomen_band_color=(0.085, 0.07, 0.05),
    abdomen_band_scale=8.0,
    thorax_stripe_color=(0.03, 0.03, 0.03),
    thorax_stripe_scale=7.0,
    min_speed=0.5,
    max_speed=2.4,
    max_acceleration=0.5,
    max_turn_rate=1.6,
    perception=7.0,
    separation_radius=2.0,
)

MOSQUITO = SpeciesProfile(
    name="mosquito",
    body_scale=0.85,
    thorax_radii=(0.18, 0.075, 0.08),
    abdomen_length=0.55,
    abdomen_radius=0.065,
    head_radii=(0.07, 0.07, 0.07),
    head_x=0.20,
    eye_radii=(0.03, 0.026, 0.032),
    eye_offset=(0.24, 0.045, 0.025),
    wing_span=1.05,
    wing_chord=0.8,
    leg_length=1.7,
    leg_hip_y=0.07,
    antenna_length=1.3,
    flap_frequency_hz=11.0,
    flap_amplitude=0.4,
    flap_base_angle=0.05,
    body_color=(0.16, 0.11, 0.06),
    abdomen_color=(0.20, 0.14, 0.08),
    eye_color=(0.02, 0.015, 0.01),
    wing_color=(0.50, 0.55, 0.60),
    wing_alpha=0.28,
    abdomen_band_color=(0.34, 0.27, 0.17),
    abdomen_band_scale=11.0,
    thorax_stripe_color=(0.30, 0.22, 0.13),
    thorax_stripe_scale=9.0,
    min_speed=0.25,
    max_speed=1.1,
    max_acceleration=0.25,
    max_turn_rate=0.9,
    perception=5.0,
    separation_radius=1.5,
)

PROFILES: dict[str, SpeciesProfile] = {profile.name: profile for profile in (FLY, MOSQUITO)}


def assign_species(
    agent_id: int,
    mode: str = "mixed",
    mosquito_fraction: float = 0.35,
    seed: int = 0,
) -> str:
    """Deterministically assign an agent to ``"fly"`` or ``"mosquito"``."""
    if not isinstance(mode, str) or mode not in {"mixed", "fly", "mosquito"}:
        raise ValueError("mode must be 'mixed', 'fly', or 'mosquito'")
    for name, value in (("agent_id", agent_id), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    if isinstance(mosquito_fraction, bool) or not isinstance(
        mosquito_fraction, (int, float, np.integer, np.floating)
    ):
        raise ValueError("mosquito_fraction must be numeric")
    if not _is_finite_number(mosquito_fraction):
        raise ValueError("mosquito_fraction must be finite")
    if not 0.0 <= mosquito_fraction <= 1.0:
        raise ValueError("mosquito_fraction must be in [0, 1]")
    if mode != "mixed":
        return mode
    if mosquito_fraction == 0.0:
        return "fly"
    if mosquito_fraction == 1.0:
        return "mosquito"
    fraction = deterministic_phase(agent_id, seed) / (2.0 * 3.141592653589793)
    return "mosquito" if fraction < mosquito_fraction else "fly"
