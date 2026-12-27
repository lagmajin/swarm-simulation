"""Deterministic visual-animation helpers shared by CG exporters.

These functions only describe presentation (for example wing motion).  They
do not alter, or claim to measure, the underlying flight simulation.
"""

from __future__ import annotations

import math

_GOLDEN_FRACTION = 0.6180339887498949


def deterministic_phase(agent_id: int, seed: int = 0) -> float:
    """Return a stable pseudo-random phase in ``[0, 2*pi)`` for an agent."""
    value = ((agent_id + 1) * _GOLDEN_FRACTION + seed * 0.3183098861837907) % 1.0
    return value * 2.0 * math.pi


def wing_flap_angle(
    time: float,
    agent_id: int,
    side: str,
    flap_frequency_hz: float = 8.0,
    amplitude: float = 0.9,
    base_angle: float = 0.35,
    seed: int = 0,
) -> float:
    """Return the wing hinge angle in radians for one side.

    ``side`` is ``"left"`` or ``"right"``.  Left and right angles have
    opposite signs because the wings extend in opposite lateral directions
    from a forward-facing insect.
    """
    if side not in {"left", "right"}:
        raise ValueError("side must be 'left' or 'right'")
    if flap_frequency_hz < 0 or amplitude < 0:
        raise ValueError("flap frequency and amplitude must be non-negative")
    phase = deterministic_phase(agent_id, seed) + 2.0 * math.pi * flap_frequency_hz * time
    angle = base_angle + amplitude * math.sin(phase)
    return angle if side == "left" else -angle


def individual_scale(agent_id: int, seed: int = 0) -> float:
    """Return a stable visual size variation between 0.9 and 1.1."""
    return 0.9 + 0.2 * (deterministic_phase(agent_id, seed) / (2.0 * math.pi))
