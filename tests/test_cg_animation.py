import math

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
    with pytest.raises(ValueError):
        wing_flap_angle(0.0, 1, "middle")
