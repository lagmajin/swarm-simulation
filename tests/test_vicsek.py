import numpy as np
import pytest

from swarm_sim.vicsek import VicsekParams, VicsekSimulation


def test_default_params_construct_simulation():
    sim = VicsekSimulation(seed=0)
    expected_n = VicsekParams().n
    assert sim.positions.shape == (expected_n, 2)
    assert sim.velocities.shape == (expected_n, 2)
    assert sim.steps == 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n": 0}, "n must be a positive integer"),
        ({"n": -3}, "n must be a positive integer"),
        ({"n": 2.5}, "n must be a positive integer"),
        ({"n": True}, "n must be a positive integer"),
        ({"width": 0}, "finite positive"),
        ({"height": -1.0}, "finite positive"),
        ({"speed": 0.0}, "finite positive"),
        ({"radius": -2.0}, "finite positive"),
        ({"dt": 0.0}, "finite positive"),
        ({"width": float("inf")}, "finite positive"),
        ({"noise": -0.1}, "non-negative"),
        ({"noise": float("nan")}, "non-negative"),
        ({"noise": True}, "non-negative"),
    ],
)
def test_params_reject_invalid_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        VicsekParams(**kwargs)


@pytest.mark.parametrize("seed", [True, -1, 1.5, "seed"])
def test_simulation_rejects_invalid_seed(seed):
    with pytest.raises(ValueError):
        VicsekSimulation(seed=seed)


def test_simulation_rejects_wrong_params_type():
    with pytest.raises(ValueError):
        VicsekSimulation(params="not-a-params")


def test_seed_reproduces_trajectory():
    params = VicsekParams(
        n=16, width=20, height=20, speed=1.0, radius=3.0, noise=0.4
    )
    a = VicsekSimulation(params, seed=123)
    b = VicsekSimulation(params, seed=123)
    for _ in range(5):
        a.step()
        b.step()
    np.testing.assert_allclose(a.positions, b.positions)
    np.testing.assert_allclose(a.velocities, b.velocities)
    assert a.order_parameter == pytest.approx(b.order_parameter)


def test_constant_speed_and_periodic_positions():
    params = VicsekParams(
        n=24,
        width=10,
        height=10,
        speed=1.5,
        radius=2.0,
        noise=0.3,
        dt=1.0,
    )
    sim = VicsekSimulation(params, seed=7)
    for _ in range(30):
        sim.step()
        np.testing.assert_allclose(
            np.linalg.norm(sim.velocities, axis=1), params.speed, rtol=1e-9
        )
        assert np.all(sim.positions >= 0.0)
        assert np.all(sim.positions[:, 0] < params.width)
        assert np.all(sim.positions[:, 1] < params.height)
    assert sim.steps == 30


def test_order_parameter_in_unit_interval():
    sim = VicsekSimulation(VicsekParams(n=20, noise=0.8), seed=3)
    for _ in range(10):
        sim.step()
        phi = sim.order_parameter
        assert 0.0 <= phi <= 1.0


def test_aligned_zero_noise_keeps_perfect_order():
    params = VicsekParams(
        n=8, width=10, height=10, speed=1.0, radius=1e6, noise=0.0
    )
    sim = VicsekSimulation(params, seed=0)
    sim.velocities = np.tile(np.array([1.0, 0.0]), (params.n, 1)) * params.speed
    sim.step()
    # Every neighbour heading is (1, 0), so the circular mean is 0 with no noise.
    np.testing.assert_allclose(sim.velocities[:, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(sim.velocities[:, 0], params.speed)
    assert sim.order_parameter == pytest.approx(1.0, abs=1e-9)
