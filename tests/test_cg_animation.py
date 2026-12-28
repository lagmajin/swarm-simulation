import math
from fractions import Fraction

import numpy as np
import pytest

from swarm_sim.cg_animation import deterministic_phase, individual_scale, wing_flap_angle


def test_phase_is_deterministic_and_scaled():
    assert deterministic_phase(3, seed=1) == deterministic_phase(3, seed=1)
    assert 0.0 <= deterministic_phase(99, seed=2) < 2 * math.pi
    assert 0.9 <= individual_scale(12, seed=1) <= 1.1


def test_left_and_right_wings_are_mirrored():
    left = wing_flap_angle(0.37, 4, "left", flap_frequency_hz=9.0)
    right = wing_flap_angle(0.37, 4, "right", flap_frequency_hz=9.0)
    assert left == pytest.approx(-right)


def test_flap_repeats_after_one_period():
    first = wing_flap_angle(0.2, 7, "left", flap_frequency_hz=5.0)
    second = wing_flap_angle(0.4, 7, "left", flap_frequency_hz=5.0)
    assert first == pytest.approx(second)


def test_invalid_wing_side_raises():
    for side in ("middle", None, [], {}):
        with pytest.raises(ValueError, match="side must be 'left' or 'right'"):
            wing_flap_angle(0.0, 1, side)


@pytest.mark.parametrize(
    ("agent_id", "seed", "message"),
    [
        (-1, 0, "agent_id must be non-negative"),
        (1.5, 0, "agent_id must be an integer"),
        (1, -1, "seed must be non-negative"),
        (1, True, "seed must be an integer"),
    ],
)
def test_phase_rejects_invalid_identity(agent_id, seed, message):
    with pytest.raises(ValueError, match=message):
        deterministic_phase(agent_id, seed)


def test_phase_accepts_numpy_integer_identity():
    phase = deterministic_phase(np.int64(3), seed=np.int32(5))

    assert 0.0 <= phase < 2.0 * math.pi


@pytest.mark.parametrize(
    ("agent_id", "seed", "message"),
    [
        (True, 0, "agent_id must be an integer"),
        (1, 2.5, "seed must be an integer"),
        ("1", 0, "agent_id must be an integer"),
    ],
)
def test_phase_rejects_non_integer_identity_types(agent_id, seed, message):
    with pytest.raises(ValueError, match=message):
        deterministic_phase(agent_id, seed)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("time", float("nan"), "time must be finite"),
        ("flap_frequency_hz", float("inf"), "flap_frequency_hz must be finite"),
        ("amplitude", True, "amplitude must be numeric"),
        ("base_angle", float("-inf"), "base_angle must be finite"),
    ],
)
def test_wing_flap_rejects_invalid_numeric_inputs(field, value, message):
    kwargs = {field: value}
    with pytest.raises(ValueError, match=message):
        if field == "time":
            wing_flap_angle(kwargs["time"], 0, "left")
        else:
            wing_flap_angle(0.0, 0, "left", **kwargs)


def test_phase_helpers_avoid_overflow_for_large_finite_inputs():
    phase = deterministic_phase(10**1000, seed=10**1200)
    assert math.isfinite(phase)
    assert 0.0 <= phase < 2.0 * math.pi
    angle = wing_flap_angle(
        1e308,
        7,
        "left",
        flap_frequency_hz=1e308,
        amplitude=0.5,
    )
    assert math.isfinite(angle)


def test_phase_keeps_fractional_product_for_large_finite_agent_id():
    golden_numerator, denominator = Fraction(
        0.6180339887498949
    ).as_integer_ratio()
    agent_factor = (
        (denominator - 1) * pow(golden_numerator, -1, denominator)
    ) % denominator
    expected_fraction = Fraction(
        agent_factor * golden_numerator, denominator
    ) % 1

    phase = deterministic_phase(agent_factor - 1, seed=0)

    assert phase == float(expected_fraction) * 2.0 * math.pi
    assert phase > 6.0


def test_wing_flap_accepts_huge_integer_time_and_frequency():
    angle = wing_flap_angle(
        10**1000,
        7,
        "left",
        flap_frequency_hz=10**900,
        amplitude=0.5,
    )

    assert math.isfinite(angle)


def test_wing_flap_rejects_finite_inputs_that_overflow_result():
    with pytest.raises(ValueError, match="computed wing angle must be finite"):
        wing_flap_angle(
            0.0,
            1,
            "left",
            amplitude=10**1000,
            base_angle=1.7e308,
        )
