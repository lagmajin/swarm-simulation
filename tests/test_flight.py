import numpy as np
import pytest

from swarm_sim.flight import FlightParams, FlightSimulation, pairwise_deltas


@pytest.mark.parametrize("dimensions", [2, 3])
def test_flight_is_reproducible(dimensions):
    params = FlightParams(n=16, dimensions=dimensions, world_size=(20.0,) * dimensions)
    a, b = FlightSimulation(params, seed=7), FlightSimulation(params, seed=7)
    for _ in range(5):
        a.step()
        b.step()
    np.testing.assert_allclose(a.positions, b.positions)
    np.testing.assert_allclose(a.velocities, b.velocities)


def test_wrap_pairwise_delta_uses_shortest_offset_in_3d():
    points = np.array([[1.0, 1.0, 1.0], [9.0, 1.0, 1.0]])
    delta = pairwise_deltas(points, (10.0, 10.0, 10.0), wrap=True)
    np.testing.assert_allclose(delta[0, 1], [-2.0, 0.0, 0.0])


@pytest.mark.parametrize("dimensions", [2, 3])
def test_reflecting_flight_stays_inside_world(dimensions):
    params = FlightParams(
        n=30,
        dimensions=dimensions,
        world_size=(10.0,) * dimensions,
        min_speed=0.5,
        max_speed=1.5,
    )
    sim = FlightSimulation(params, seed=13)
    for _ in range(100):
        sim.step()
    assert np.all(sim.positions >= 0)
    assert np.all(sim.positions <= np.asarray(params.world_size))
    speed = np.linalg.norm(sim.velocities, axis=1)
    assert np.all(speed >= params.min_speed - 1e-9)
    assert np.all(speed <= params.max_speed + 1e-9)


def test_no_interaction_model_has_no_alignment_or_cohesion_force():
    params = FlightParams(
        n=12,
        dimensions=2,
        world_size=(100.0, 100.0),
        boundary="open",
        noise=0.0,
        separation_weight=0.0,
        alignment_weight=0.0,
        cohesion_weight=0.0,
    )
    sim = FlightSimulation(params, seed=21)
    old_velocity = sim.velocities.copy()
    sim.step()
    np.testing.assert_allclose(sim.velocities, old_velocity)


def test_open_boundary_allows_agents_to_leave_observation_box():
    params = FlightParams(
        n=1,
        dimensions=2,
        world_size=(2.0, 2.0),
        boundary="open",
        min_speed=1.0,
        max_speed=1.0,
        noise=0.0,
        separation_weight=0.0,
        max_turn_rate=3.0,
        dt=0.5,
    )
    sim = FlightSimulation(params, seed=2)
    sim.positions[:] = [1.9, 1.9]
    sim.velocities[:] = [1.0, 0.0]
    sim.step()
    assert sim.metrics()["inside_fraction"] < 1.0


def test_invalid_dimensions_and_boundary_raise():
    with pytest.raises(ValueError):
        FlightParams(dimensions=4)
    with pytest.raises(ValueError):
        FlightParams(boundary="teleport")
