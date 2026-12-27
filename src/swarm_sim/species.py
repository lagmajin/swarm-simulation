"""Stylised visual species profiles for CG rendering.

These profiles describe *presentation archetypes* (a stout fly-like insect
versus a slender mosquito-like insect), not measured entomology.  They only
affect proportions, colours and wing motion in renderers; the flight
simulation itself is species-agnostic unless a caller passes parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

from swarm_sim.cg_animation import deterministic_phase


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

    def __post_init__(self) -> None:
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
)

PROFILES: dict[str, SpeciesProfile] = {profile.name: profile for profile in (FLY, MOSQUITO)}


def assign_species(
    agent_id: int,
    mode: str = "mixed",
    mosquito_fraction: float = 0.35,
    seed: int = 0,
) -> str:
    """Deterministically assign an agent to ``"fly"`` or ``"mosquito"``."""
    if mode not in {"mixed", "fly", "mosquito"}:
        raise ValueError("mode must be 'mixed', 'fly', or 'mosquito'")
    if not 0.0 <= mosquito_fraction <= 1.0:
        raise ValueError("mosquito_fraction must be in [0, 1]")
    if mode != "mixed":
        return mode
    fraction = deterministic_phase(agent_id, seed) / (2.0 * 3.141592653589793)
    return "mosquito" if fraction < mosquito_fraction else "fly"
