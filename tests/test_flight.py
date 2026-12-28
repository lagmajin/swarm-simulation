import copy
from dataclasses import asdict
import json
import math

import numpy as np
import pytest

from swarm_sim.flight import (
    FlightParams,
    FlightSimulation,
    mean_spatial_spread,
    pairwise_deltas,
)
from swarm_sim.species import FLY, MOSQUITO


def test_flight_params_normalizes_numpy_integer_fields_for_json_metadata():
    params = FlightParams(
        n=np.int64(3),
        dimensions=np.int64(2),
        species_seed=np.int64(4),
        leader_seed=np.int64(5),
    )

    assert all(
        type(getattr(params, name)) is int
        for name in ("n", "dimensions", "species_seed", "leader_seed")
    )
    serialized = json.loads(json.dumps(asdict(params)))
    assert serialized["n"] == 3
    assert serialized["dimensions"] == 2
    assert serialized["species_seed"] == 4
    assert serialized["leader_seed"] == 5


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


def test_wrapped_pairwise_deltas_are_antisymmetric_at_half_world_ties():
    positions = np.asarray([[0.0, 0.0], [5.0, 5.0]])

    delta = pairwise_deltas(positions, (10.0, 10.0), wrap=True)

    np.testing.assert_array_equal(delta[0, 1], [5.0, 5.0])
    np.testing.assert_array_equal(delta[1, 0], [-5.0, -5.0])


def test_mean_spatial_spread_uses_shortest_wrap_displacements():
    params = FlightParams(
        n=2,
        dimensions=2,
        world_size=(10.0, 10.0),
        boundary="wrap",
    )

    spread = mean_spatial_spread(
        np.asarray([[0.1, 5.0], [9.9, 5.0]]),
        params,
    )

    assert spread == pytest.approx(0.05, abs=1e-12)


def test_mean_spatial_spread_preserves_linear_behavior_without_wrap():
    params = FlightParams(
        n=2,
        dimensions=2,
        world_size=(10.0, 10.0),
        boundary="open",
    )

    spread = mean_spatial_spread(np.asarray([[0.0, 2.0], [4.0, 6.0]]), params)

    assert spread == pytest.approx(2.0)


def test_open_spatial_spread_avoids_overflow_from_large_coordinate_offsets():
    params = FlightParams(
        n=2,
        dimensions=2,
        world_size=(10.0, 10.0),
        boundary="open",
    )
    positions = np.asarray([[1.0e308, 0.0], [1.1e308, 0.0]])

    with np.errstate(over="raise", invalid="raise"):
        spread = mean_spatial_spread(positions, params)

    assert np.isfinite(spread)
    assert spread == pytest.approx(2.5e306, rel=1e-12)


def test_wrap_pairwise_delta_handles_large_finite_coordinates():
    points = np.asarray([[1e308, -1e308], [-1e308, 1e308]])

    delta = pairwise_deltas(points, (10.0, 10.0), wrap=True)

    assert np.all(np.isfinite(delta))
    assert np.all(np.abs(delta) <= 5.0)
    np.testing.assert_allclose(delta[0, 1], -delta[1, 0])
    np.testing.assert_array_equal(np.diagonal(delta, axis1=0, axis2=1), 0.0)


@pytest.mark.parametrize("positions", [np.array([1.0, 2.0]), np.empty((3, 0))])
def test_pairwise_deltas_rejects_invalid_position_shape(positions):
    with pytest.raises(ValueError, match="positions must have shape"):
        pairwise_deltas(positions, (10.0, 10.0), wrap=True)


@pytest.mark.parametrize("wrap", ["false", 0, 1, None])
def test_pairwise_deltas_rejects_non_boolean_wrap_option(wrap):
    with pytest.raises(ValueError, match="wrap must be a boolean"):
        pairwise_deltas(np.zeros((2, 2)), (10.0, 10.0), wrap=wrap)


def test_pairwise_deltas_rejects_nonnumeric_positions_with_value_error():
    positions = np.asarray([["not-a-coordinate", "0"], ["1", "2"]], dtype=object)

    with pytest.raises(
        ValueError, match="positions must contain finite numeric coordinates"
    ):
        pairwise_deltas(positions, (10.0, 10.0), wrap=True)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_pairwise_deltas_rejects_nonfinite_positions(invalid):
    positions = np.array([[1.0, 1.0], [invalid, 2.0]])
    with pytest.raises(ValueError, match="positions must contain only finite values"):
        pairwise_deltas(positions, (10.0, 10.0), wrap=False)


def test_pairwise_deltas_rejects_overflowing_open_displacement():
    positions = np.asarray([[1.7e308, 0.0], [-1.7e308, 0.0]])

    with pytest.raises(
        ValueError, match="pairwise displacement is not representable as finite values"
    ):
        pairwise_deltas(positions, (10.0, 10.0), wrap=False)


@pytest.mark.parametrize(
    "world_size",
    [
        (10.0,),
        (10.0, 10.0, 10.0),
        (10.0, 0.0),
        (10.0, float("nan")),
        (True, 10.0),
        (10.0, np.bool_(True)),
    ],
)
def test_pairwise_deltas_rejects_invalid_wrap_world_size(world_size):
    positions = np.array([[1.0, 1.0], [2.0, 2.0]])
    with pytest.raises(ValueError, match="world_size"):
        pairwise_deltas(positions, world_size, wrap=True)


def test_pairwise_deltas_rejects_nonnumeric_wrap_world_size_with_value_error():
    positions = np.asarray([[1.0, 1.0], [2.0, 2.0]])

    with pytest.raises(
        ValueError, match="world_size values must be finite and positive"
    ):
        pairwise_deltas(positions, (10.0, "wide"), wrap=True)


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


@pytest.mark.parametrize(
    ("unfolded_x", "expected_position_x", "expected_velocity_x"),
    [
        (25.0, 5.0, 2.0),
        (35.0, 5.0, -2.0),
        (-10.0, 10.0, -2.0),
        (30.0, 10.0, -2.0),
        (-30.0, 10.0, -2.0),
    ],
)
def test_reflection_velocity_direction_tracks_number_of_wall_crossings(
    unfolded_x, expected_position_x, expected_velocity_x
):
    sim = FlightSimulation(
        FlightParams(
            n=1,
            dimensions=2,
            world_size=(10.0, 10.0),
            boundary="reflect",
            noise=0.0,
        ),
        seed=0,
    )
    sim.positions[:] = [[unfolded_x, 5.0]]
    sim.velocities[:] = [[2.0, 0.0]]

    sim._apply_boundary()

    assert sim.positions[0, 0] == pytest.approx(expected_position_x)
    assert sim.velocities[0, 0] == pytest.approx(expected_velocity_x)


@pytest.mark.parametrize(
    ("unfolded_x", "expected_position_x", "expected_velocity_x"),
    [
        (1.5e308, 0.5e308, -2.0),
        (-1.5e308, 0.5e308, 2.0),
    ],
)
def test_reflection_avoids_period_overflow_for_large_worlds(
    unfolded_x, expected_position_x, expected_velocity_x
):
    sim = FlightSimulation(
        FlightParams(
            n=1,
            dimensions=2,
            world_size=(1e308, 10.0),
            boundary="reflect",
            noise=0.0,
        ),
        seed=0,
    )
    sim.positions[:] = [[unfolded_x, 5.0]]
    sim.velocities[:] = [[2.0, 0.0]]

    sim._apply_boundary()

    assert np.isfinite(sim.positions[0, 0])
    assert sim.positions[0, 0] == pytest.approx(expected_position_x)
    assert sim.velocities[0, 0] == pytest.approx(expected_velocity_x)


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


def test_altitude_target_steers_3d_flight_toward_requested_height():
    sim = FlightSimulation(
        FlightParams(
            n=1,
            dimensions=3,
            world_size=(20.0, 20.0, 20.0),
            boundary="open",
            min_speed=0.0,
            max_speed=2.0,
            max_acceleration=2.0,
            max_turn_rate=2.0,
            noise=0.0,
            separation_weight=0.0,
            altitude_target=10.0,
            altitude_weight=1.0,
        ),
        seed=2,
    )
    sim.positions[:] = [[10.0, 10.0, 2.0]]
    sim.velocities[:] = [[1.0, 0.0, 0.0]]

    sim.step()

    assert sim.velocities[0, 2] > 0.0
    assert sim.positions[0, 2] > 2.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dimensions": 2, "altitude_target": 5.0}, "altitude_target requires a 3D"),
        ({"altitude_weight": 0.5}, "altitude_weight requires altitude_target"),
        ({"dimensions": 3, "altitude_target": "high"}, "altitude_target must be numeric"),
        ({"dimensions": 3, "altitude_weight": -0.1}, "steering weights must be non-negative"),
    ],
)
def test_altitude_control_rejects_invalid_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        FlightParams(**kwargs)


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


def test_mixed_species_respect_per_species_speed_bounds():
    params = FlightParams(
        n=60,
        dimensions=3,
        world_size=(30.0, 30.0, 15.0),
        species_mode="mixed",
        mosquito_fraction=0.4,
    )
    sim = FlightSimulation(params, seed=5)
    assert "fly" in sim.agent_species and "mosquito" in sim.agent_species
    for _ in range(30):
        sim.step()
    speed = np.linalg.norm(sim.velocities, axis=1)
    fly = np.array([name == "fly" for name in sim.agent_species])
    assert np.all(speed[fly] >= FLY.min_speed - 1e-9)
    assert np.all(speed[fly] <= FLY.max_speed + 1e-9)
    assert np.all(speed[~fly] >= MOSQUITO.min_speed - 1e-9)
    assert np.all(speed[~fly] <= MOSQUITO.max_speed + 1e-9)
    # Mosquitoes are the slower archetype on average in this hypothesis.
    assert speed[~fly].mean() < speed[fly].mean()


def test_mixed_species_initial_speed_clamp_handles_large_finite_values():
    sim = FlightSimulation(
        FlightParams(
            n=20,
            dimensions=2,
            species_mode="mixed",
            max_speed=1e200,
        ),
        seed=5,
    )
    speed = np.hypot.reduce(np.abs(sim.velocities), axis=1)
    fly = np.asarray([name == "fly" for name in sim.agent_species])

    assert np.all(speed[fly] >= FLY.min_speed - 1e-12)
    assert np.all(speed[fly] <= FLY.max_speed + 1e-12)
    assert np.all(speed[~fly] >= MOSQUITO.min_speed - 1e-12)
    assert np.all(speed[~fly] <= MOSQUITO.max_speed + 1e-12)


@pytest.mark.parametrize("fraction, expected", [(0.0, "fly"), (1.0, "mosquito")])
def test_species_fraction_endpoints_are_single_species(fraction, expected):
    params = FlightParams(
        n=12, dimensions=2, species_mode="mixed", mosquito_fraction=fraction
    )
    sim = FlightSimulation(params, seed=1)
    assert set(sim.agent_species) == {expected}


def test_invalid_species_mode_raises():
    with pytest.raises(ValueError):
        FlightParams(species_mode="all")
    with pytest.raises(ValueError):
        FlightParams(species_mode="mixed", mosquito_fraction=2.0)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("positions", None, "positions must have shape"),
        ("positions", np.zeros((1, 2)), "positions must have shape"),
        (
            "velocities",
            np.asarray([[np.nan, 0.0], [0.0, 0.0]]),
            "velocities must contain only finite",
        ),
        (
            "predator_positions",
            np.asarray([[np.inf, 0.0]]),
            "predator_positions must contain only finite",
        ),
        (
            "predator_velocities",
            np.zeros((2, 2)),
            "predator_velocities must have shape",
        ),
    ],
)
def test_step_rejects_invalid_mutated_state_without_advancing(field, value, message):
    sim = FlightSimulation(
        FlightParams(n=2, dimensions=2, predator_enabled=True),
        seed=3,
    )
    positions_before = sim.positions.copy()
    velocities_before = sim.velocities.copy()
    sim.steps = 0
    setattr(sim, field, value)

    with pytest.raises(ValueError, match=message):
        sim.step()

    assert sim.steps == 0
    if field != "positions":
        np.testing.assert_array_equal(sim.positions, positions_before)
    if field != "velocities":
        np.testing.assert_array_equal(sim.velocities, velocities_before)
    assert sim._prev_velocities is None


def test_flight_step_overflow_rolls_back_state_and_random_generator():
    sim = FlightSimulation(
        FlightParams(
            n=1,
            dimensions=2,
            world_size=(1e308, 1e308),
            boundary="open",
            wind=(1e308, 0.0),
            dt=2.0,
            noise=0.0,
        ),
        seed=31,
    )
    positions = sim.positions.copy()
    velocities = sim.velocities.copy()
    rng_state = copy.deepcopy(sim.rng.bit_generator.state)

    with pytest.raises(ValueError, match="step would produce non-finite positions"):
        sim.step()

    np.testing.assert_array_equal(sim.positions, positions)
    np.testing.assert_array_equal(sim.velocities, velocities)
    assert sim.rng.bit_generator.state == rng_state
    assert sim.steps == 0
    assert sim._prev_velocities is None


def _predator_test_sims():
    common = dict(
        n=1,
        dimensions=2,
        world_size=(20.0, 20.0),
        boundary="open",
        min_speed=0.5,
        max_speed=2.0,
        noise=0.0,
        separation_weight=0.0,
        dt=0.5,
        avoidance_radius=10.0,
    )
    sims = []
    for enabled in (False, True):
        sim = FlightSimulation(
            FlightParams(predator_enabled=enabled, **common), seed=3
        )
        sim.positions[:] = [10.0, 10.0]
        sim.velocities[:] = [1.0, 0.0]
        if enabled:
            sim.predator_positions[:] = [11.0, 10.0]
            sim.predator_velocities[:] = [0.0, 0.0]
        sims.append(sim)
    return sims


def test_predator_avoidance_slows_prey_fleeing_toward_it():
    absent, present = _predator_test_sims()
    absent.step()
    present.step()
    assert present.velocities[0, 0] < absent.velocities[0, 0]
    metrics = present.metrics()
    assert metrics["predator_distance_min"] < 10.0
    assert metrics["within_avoidance_fraction"] == pytest.approx(1.0)


def test_predator_moves_and_metrics_report_nan_when_absent():
    sim = FlightSimulation(
        FlightParams(n=10, dimensions=2, predator_enabled=True), seed=4
    )
    start = sim.predator_positions.copy()
    for _ in range(10):
        sim.step()
    assert np.all(np.isfinite(sim.predator_positions))
    assert not np.allclose(sim.predator_positions, start)
    speed = np.linalg.norm(sim.predator_velocities, axis=1)
    assert np.all(speed <= sim.params.predator_speed + 1e-9)

    absent = FlightSimulation(FlightParams(n=10, dimensions=2), seed=4)
    assert math.isnan(absent.metrics()["predator_distance_mean"])


def test_predator_speed_clamp_preserves_heading_after_norm_overflow():
    sim = FlightSimulation(
        FlightParams(
            n=1,
            dimensions=2,
            boundary="open",
            predator_enabled=True,
            predator_speed=2.0,
            predator_max_acceleration=0.5,
            noise=0.0,
            separation_weight=0.0,
        ),
        seed=4,
    )
    sim.positions[:] = [[15.0, 15.0]]
    sim.predator_positions[:] = [[10.0, 10.0]]
    sim.predator_velocities[:] = [[1.7e308, 1.7e308]]

    sim._step_predator()

    speed = np.hypot.reduce(np.abs(sim.predator_velocities[0]))
    assert speed == pytest.approx(2.0)
    assert np.all(sim.predator_velocities[0] > 0.0)
    assert np.all(sim.predator_positions[0] > [10.0, 10.0])


def test_flight_metrics_keep_large_finite_speeds_stable():
    sim = FlightSimulation(FlightParams(n=2, dimensions=2), seed=4)
    sim.velocities[:] = [[1e200, 0.0], [0.0, 1e200]]

    metrics = sim.metrics()

    assert metrics["mean_speed"] == pytest.approx(1e200)
    assert metrics["polarization"] == pytest.approx(math.sqrt(0.5))


def test_flight_mean_speed_stays_finite_when_one_agent_norm_overflows():
    sim = FlightSimulation(FlightParams(n=2, dimensions=2), seed=4)
    sim.velocities[:] = [[1.7e308, 1.7e308], [0.0, 0.0]]

    mean_speed = sim.metrics()["mean_speed"]

    assert mean_speed == pytest.approx(math.sqrt(2.0) * 0.5 * 1.7e308)


@pytest.mark.parametrize(
    ("field", "value", "message", "predator_enabled"),
    [
        ("positions", np.zeros((1, 2)), "positions must have shape", False),
        (
            "velocities",
            np.asarray([[np.nan, 0.0], [0.0, 0.0]]),
            "velocities must contain only finite values",
            False,
        ),
        (
            "predator_positions",
            np.asarray([[np.inf, 0.0]]),
            "predator_positions must contain only finite values",
            True,
        ),
        (
            "predator_velocities",
            np.zeros((2, 2)),
            "predator_velocities must have shape",
            True,
        ),
    ],
)
def test_flight_metrics_reject_invalid_mutated_state(
    field, value, message, predator_enabled
):
    sim = FlightSimulation(
        FlightParams(n=2, dimensions=2, predator_enabled=predator_enabled),
        seed=4,
    )
    setattr(sim, field, value)

    with pytest.raises(ValueError, match=message):
        sim.metrics()


@pytest.mark.parametrize(
    "leader_mask",
    [
        np.asarray([True]),
        np.asarray([1, 0], dtype=np.int64),
    ],
)
@pytest.mark.parametrize("operation", ["step", "metrics"])
def test_flight_rejects_invalid_mutated_leader_mask(leader_mask, operation):
    sim = FlightSimulation(
        FlightParams(n=2, dimensions=2, leader_enabled=True),
        seed=4,
    )
    sim.leader_mask = leader_mask

    with pytest.raises(ValueError, match="leader_mask must be a boolean array"):
        getattr(sim, operation)()


def test_flight_polarization_keeps_extreme_finite_velocity_directions():
    sim = FlightSimulation(
        FlightParams(n=2, dimensions=2, boundary="open"),
        seed=4,
    )
    sim.velocities[:] = [[1e308, 1e308], [5e307, 5e307]]

    assert sim.metrics()["polarization"] == pytest.approx(1.0)

    sim.velocities[1] = [-1e308, -1e308]
    assert sim.metrics()["polarization"] == pytest.approx(0.0, abs=1e-15)


def test_flight_metrics_keep_large_unwrapped_distances_stable():
    sim = FlightSimulation(
        FlightParams(
            n=2,
            dimensions=2,
            world_size=(1e201, 1e201),
            boundary="open",
            perception=1.5e200,
        ),
        seed=4,
    )
    sim.positions[:] = [[0.0, 0.0], [1e200, 1e200]]

    metrics = sim.metrics()

    assert metrics["mean_nearest_distance"] == pytest.approx(math.sqrt(2) * 1e200)
    assert metrics["mean_neighbors"] == pytest.approx(1.0)


def test_flight_step_clamps_large_finite_speeds_without_zeroing_velocity():
    sim = FlightSimulation(
        FlightParams(
            n=1,
            dimensions=2,
            boundary="open",
            min_speed=0.5,
            max_speed=2.0,
            noise=0.0,
            separation_weight=0.0,
        ),
        seed=4,
    )
    sim.positions[:] = [[10.0, 10.0]]
    sim.velocities[:] = [[1e200, 0.0]]

    sim.step()

    speed = np.hypot.reduce(np.abs(sim.velocities[0]))
    assert speed == pytest.approx(2.0)
    assert sim.velocities[0, 0] > 0.0
    assert sim.steps == 1


def test_flight_step_clamps_speed_when_finite_components_have_overflowing_norm():
    sim = FlightSimulation(
        FlightParams(
            n=1,
            dimensions=2,
            boundary="open",
            min_speed=0.5,
            max_speed=2.0,
            noise=0.0,
            separation_weight=0.0,
        ),
        seed=4,
    )
    sim.velocities[:] = [[1.7e308, 1.7e308]]

    sim.step()

    speed = np.hypot.reduce(np.abs(sim.velocities[0]))
    assert speed == pytest.approx(2.0)
    assert np.all(sim.velocities[0] > 0.0)


def test_flight_step_restores_minimum_speed_for_stopped_agents():
    params = FlightParams(
        n=1,
        dimensions=2,
        boundary="open",
        min_speed=0.5,
        max_speed=2.0,
        noise=0.0,
        separation_weight=0.0,
    )
    first, second = FlightSimulation(params, seed=9), FlightSimulation(params, seed=9)
    first.velocities[:] = 0.0
    second.velocities[:] = 0.0

    first.step()
    second.step()

    assert np.hypot.reduce(np.abs(first.velocities[0])) == pytest.approx(0.5)
    np.testing.assert_array_equal(first.velocities, second.velocities)


def test_invalid_predator_params_raise():
    with pytest.raises(ValueError):
        FlightParams(predator_enabled=True, predator_speed=0.0)
    with pytest.raises(ValueError):
        FlightParams(predator_enabled=True, avoidance_radius=0.0)
    with pytest.raises(ValueError):
        FlightParams(predator_enabled=True, avoidance_weight=-1.0)


def _leader_test_sims():
    common = dict(
        n=2,
        dimensions=2,
        world_size=(20.0, 20.0),
        boundary="open",
        min_speed=0.5,
        max_speed=2.0,
        noise=0.0,
        separation_weight=0.0,
        dt=0.5,
        leader_follow_weight=2.0,
    )
    sims = []
    for enabled in (False, True):
        sim = FlightSimulation(
            FlightParams(leader_enabled=enabled, leader_fraction=0.5, **common),
            seed=11,
        )
        sim.positions[:] = [[15.0, 10.0], [10.0, 10.0]]
        sim.velocities[:] = [[0.0, 1.0], [-1.0, 0.0]]
        if enabled:
            sim.leader_mask = np.array([True, False])
            sim.agent_roles = ["leader", "follower"]
        sims.append(sim)
    return sims


def test_leader_attraction_pulls_follower_toward_leader():
    absent, present = _leader_test_sims()
    absent.step()
    present.step()
    # Follower (agent 1) starts moving away from the leader at +x; the
    # leader-following term should increase its x-velocity relative to absent.
    assert present.velocities[1, 0] > absent.velocities[1, 0]


def test_leader_assignment_endpoints_and_metrics():
    none_sim = FlightSimulation(
        FlightParams(n=20, dimensions=2, leader_enabled=True, leader_fraction=0.0),
        seed=2,
    )
    assert not none_sim.leader_mask.any()
    assert math.isnan(none_sim.metrics()["leader_distance_mean"])

    all_sim = FlightSimulation(
        FlightParams(n=20, dimensions=2, leader_enabled=True, leader_fraction=1.0),
        seed=2,
    )
    assert all_sim.leader_mask.all()
    assert all_sim.metrics()["leader_count"] == 20.0

    disabled = FlightSimulation(FlightParams(n=20, dimensions=2), seed=2)
    assert disabled.metrics()["leader_count"] == 0.0
    assert disabled.agent_roles == ["none"] * 20


def test_leader_metrics_do_not_corrupt_nearest_neighbor():
    sim = FlightSimulation(
        FlightParams(
            n=30,
            dimensions=2,
            leader_enabled=True,
            leader_fraction=0.2,
        ),
        seed=9,
    )
    for _ in range(5):
        sim.step()
    delta = pairwise_deltas(sim.positions, sim.params.world_size, wrap=False)
    distance = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(distance, np.inf)
    expected = float(distance.min(axis=1).mean())
    assert sim.metrics()["mean_nearest_distance"] == pytest.approx(expected)


def test_single_agent_metrics_report_undefined_nearest_neighbor_not_infinite():
    sim = FlightSimulation(FlightParams(n=1, dimensions=2), seed=0)
    sim.step()
    assert math.isnan(sim.metrics()["mean_nearest_distance"])


def test_follower_velocity_alignment_metrics_are_bounded():
    sim = FlightSimulation(
        FlightParams(
            n=40, dimensions=3, leader_enabled=True, leader_fraction=0.2
        ),
        seed=6,
    )
    for _ in range(10):
        sim.step()
    metrics = sim.metrics()
    assert -1.0 <= metrics["follower_leader_velocity_alignment"] <= 1.0
    assert -1.0 <= metrics["follower_waypoint_velocity_alignment"] <= 1.0

    absent = FlightSimulation(FlightParams(n=10, dimensions=2), seed=6)
    assert math.isnan(absent.metrics()["follower_leader_velocity_alignment"])


def test_leader_velocity_term_pulls_follower_velocity_toward_leader():
    sims = []
    for weight in (0.0, 2.0):
        sim = FlightSimulation(
            FlightParams(
                n=2,
                dimensions=2,
                world_size=(20.0, 20.0),
                boundary="open",
                min_speed=0.5,
                max_speed=2.0,
                noise=0.0,
                separation_weight=0.0,
                dt=0.5,
                leader_enabled=True,
                leader_fraction=0.5,
                leader_follow_weight=0.0,
                leader_velocity_weight=weight,
            ),
            seed=11,
        )
        sim.leader_mask = np.array([True, False])
        sim.agent_roles = ["leader", "follower"]
        sim.positions[:] = [[15.0, 10.0], [10.0, 10.0]]
        sim.velocities[:] = [[0.0, 1.0], [-1.0, 0.0]]
        sims.append(sim)
    plain, aligned = sims
    plain.step()
    aligned.step()
    # Follower starts moving in -x; the leader moves in +y.  Velocity
    # alignment should add +y velocity relative to the plain rule.
    assert aligned.velocities[1, 1] > plain.velocities[1, 1]
    with pytest.raises(ValueError):
        FlightParams(leader_enabled=True, leader_velocity_weight=-1.0)


def test_wrapped_leader_waypoint_uses_shortest_periodic_direction():
    sim = FlightSimulation(
        FlightParams(
            n=1,
            dimensions=2,
            world_size=(20.0, 20.0),
            boundary="wrap",
            min_speed=0.0,
            max_speed=2.0,
            max_acceleration=10.0,
            max_turn_rate=100.0,
            dt=1.0,
            noise=0.0,
            separation_weight=0.0,
            alignment_weight=0.0,
            cohesion_weight=0.0,
            leader_enabled=True,
            leader_fraction=1.0,
            leader_waypoint_radius_fraction=0.75,
            leader_waypoint_speed=0.0,
            leader_waypoint_weight=1.0,
        ),
        seed=4,
    )
    sim.positions[:] = [[7.0, 10.0]]
    sim.velocities[:] = [[1.0, 0.0]]

    sim.step()

    # The waypoint x=25 wraps to x=5, so the shortest direction is negative.
    assert sim.velocities[0, 0] < 0.0


def test_remove_leaders_disables_influence_but_keeps_provenance():
    sim = FlightSimulation(
        FlightParams(n=20, dimensions=2, leader_enabled=True, leader_fraction=0.25),
        seed=3,
    )
    former = sim.leader_mask.copy()
    assert former.any()
    sim.remove_leaders()
    assert not sim.leader_mask.any()
    assert sim.metrics()["leader_count"] == 0.0
    assert math.isnan(sim.metrics()["follower_leader_velocity_alignment"])
    assert {sim.agent_roles[i] for i in np.where(former)[0]} == {"removed_leader"}
    for _ in range(5):
        sim.step()
    assert np.all(np.isfinite(sim.positions))


def test_remove_leaders_validates_mask_before_changing_roles():
    sim = FlightSimulation(
        FlightParams(n=3, dimensions=2, leader_enabled=True, leader_fraction=0.5),
        seed=3,
    )
    original_roles = sim.agent_roles.copy()
    sim.leader_mask = np.ones(1, dtype=bool)

    with pytest.raises(ValueError, match="leader_mask must be a boolean array"):
        sim.remove_leaders()

    assert sim.agent_roles == original_roles
    assert sim.leader_mask.shape == (1,)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("world_size", ("50", 50)),
        ("target", (True, 0.0)),
        ("wind", (0.0, "calm")),
    ],
)
def test_flight_params_rejects_nonnumeric_tuple_components(field, value):
    with pytest.raises(ValueError, match=f"{field} values must be numeric"):
        FlightParams(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [("world_size", 50.0), ("target", 1.0), ("wind", "north")],
)
def test_flight_params_rejects_non_sequence_vectors(field, value):
    with pytest.raises(ValueError, match=f"{field} must be a sequence"):
        FlightParams(**{field: value})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("world_size", ("wide", 20.0), "world_size values must be numeric"),
        ("world_size", (float("inf"), 20.0), "world_size values must be finite"),
        ("world_size", (0.0, 20.0), "world_size must contain one positive value"),
    ],
)
def test_flight_params_rejects_invalid_world_size_values(field, value, message):
    with pytest.raises(ValueError, match=message):
        FlightParams(**{field: value})


@pytest.mark.parametrize("field", ["world_size", "target", "wind"])
@pytest.mark.parametrize("container", ["list", "array"])
def test_flight_params_freezes_mutable_vector_inputs(field, container):
    values = [10.0, 20.0]
    if container == "array":
        values = np.asarray(values)
    params = FlightParams(**{field: values})

    values[0] = 999.0

    assert getattr(params, field) == (10.0, 20.0)
    assert isinstance(getattr(params, field), tuple)


@pytest.mark.parametrize("field", ["species_seed", "leader_seed"])
def test_flight_params_rejects_negative_deterministic_seeds(field):
    with pytest.raises(ValueError, match=f"{field} must be non-negative"):
        FlightParams(**{field: -1})


def test_waypoint_speed_matches_radius_times_angular_speed():
    sim = FlightSimulation(
        FlightParams(
            n=5,
            dimensions=2,
            world_size=(50.0, 50.0),
            leader_enabled=True,
            leader_waypoint_radius_fraction=0.25,
            leader_waypoint_speed=0.2,
        ),
        seed=1,
    )
    velocity = sim._leader_waypoint(1) - sim._leader_waypoint(0)
    speed = float(np.linalg.norm(velocity) / sim.params.dt)
    # Orbit radius 12.5 at 0.2 rad/s -> 2.5 units/s (finite-difference approx).
    assert speed == pytest.approx(2.5, abs=0.05)


def test_wrapped_waypoint_alignment_uses_shortest_periodic_displacement():
    sim = FlightSimulation(
        FlightParams(
            n=2,
            dimensions=2,
            world_size=(10.0, 10.0),
            boundary="wrap",
            leader_enabled=True,
            leader_fraction=0.5,
            leader_waypoint_radius_fraction=1.0,
            leader_waypoint_speed=2.8,
            alignment_weight=0.0,
            cohesion_weight=0.0,
            separation_weight=0.0,
            leader_follow_weight=0.0,
            leader_velocity_weight=0.0,
        ),
        seed=0,
    )
    sim.leader_mask[:] = [True, False]
    current_waypoint = sim._leader_waypoint(0)
    next_waypoint = sim._leader_waypoint(1)
    displacement = next_waypoint - current_waypoint
    displacement = (displacement + 5.0) % 10.0 - 5.0
    follower_velocity = displacement / np.linalg.norm(displacement)
    sim.velocities[:] = [[1.0, 0.0], follower_velocity]

    metrics = sim.metrics()

    assert metrics["follower_waypoint_velocity_alignment"] == pytest.approx(1.0)


def test_leader_waypoint_phase_stays_finite_when_intermediate_product_overflows():
    sim = FlightSimulation(
        FlightParams(
            n=1,
            dimensions=2,
            world_size=(50.0, 50.0),
            leader_enabled=True,
            leader_waypoint_speed=1e308,
            dt=1e308,
        ),
        seed=0,
    )

    waypoint = sim._leader_waypoint(step=1)

    assert np.all(np.isfinite(waypoint))
    assert np.all(waypoint >= 0.0)
    assert np.all(waypoint <= np.asarray(sim.params.world_size))


def test_flight_mean_nearest_distance_avoids_overflowing_sum():
    sim = FlightSimulation(
        FlightParams(
            n=2,
            dimensions=2,
            world_size=(1.7e308, 1.7e308),
            boundary="wrap",
        ),
        seed=0,
    )
    sim.positions[:] = [[0.0, 0.0], [0.85e308, 0.85e308]]

    mean_distance = sim.metrics()["mean_nearest_distance"]

    assert np.isfinite(mean_distance)
    assert mean_distance == pytest.approx(np.sqrt(2.0) * 0.85e308)


def test_midrun_boundary_switch_to_open_lets_agents_leave():
    sim = FlightSimulation(
        FlightParams(
            n=3,
            dimensions=2,
            world_size=(4.0, 4.0),
            boundary="reflect",
            min_speed=1.0,
            max_speed=1.0,
            noise=0.0,
            separation_weight=0.0,
            dt=0.5,
        ),
        seed=8,
    )
    sim.positions[:] = [[3.9, 2.0], [2.0, 2.0], [1.0, 1.0]]
    sim.velocities[:] = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    from dataclasses import replace

    sim.params = replace(sim.params, boundary="open")
    sim.step()
    assert sim.positions[0, 0] > sim.params.world_size[0]


def test_wall_collision_rate_and_velocity_persistence_metrics():
    sim = FlightSimulation(
        FlightParams(
            n=3,
            dimensions=2,
            world_size=(4.0, 4.0),
            boundary="reflect",
            min_speed=1.0,
            max_speed=1.0,
            noise=0.0,
            separation_weight=0.0,
            dt=0.5,
        ),
        seed=8,
    )
    assert math.isnan(sim.metrics()["velocity_persistence"])
    sim.positions[:] = [[3.9, 2.0], [2.0, 2.0], [1.0, 1.0]]
    sim.velocities[:] = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    sim.step()
    metrics = sim.metrics()
    # One agent crossed a wall and flipped one velocity component.
    assert metrics["wall_collision_rate"] == pytest.approx(1 / 3)
    # Straight flight for two agents, one flipped: mean cosine = ( -1 + 1 + 1 )/3.
    assert metrics["velocity_persistence"] == pytest.approx(1 / 3)


def test_velocity_persistence_preserves_extreme_finite_headings():
    sim = FlightSimulation(FlightParams(n=2, dimensions=2), seed=4)
    sim._prev_velocities = np.asarray(
        [[1.7e308, 1.7e308], [1.7e308, 0.0]]
    )
    sim.velocities[:] = [[1.7e308, 0.0], [-1.7e308, 0.0]]

    persistence = sim.metrics()["velocity_persistence"]

    assert persistence == pytest.approx((math.sqrt(0.5) - 1.0) / 2.0)


def test_wall_collision_rate_counts_agents_not_crossed_axes():
    sim = FlightSimulation(
        FlightParams(
            n=2,
            dimensions=3,
            world_size=(10.0, 10.0, 10.0),
            boundary="reflect",
            noise=0.0,
        ),
        seed=4,
    )
    sim.positions[:] = [[11.0, 12.0, 5.0], [4.0, 5.0, 6.0]]

    sim._apply_boundary()

    assert sim.wall_flips_last_step == 1
    assert sim.metrics()["wall_collision_rate"] == pytest.approx(0.5)


def test_predator_wall_reflection_does_not_change_agent_collision_rate():
    sim = FlightSimulation(
        FlightParams(
            n=2,
            dimensions=2,
            world_size=(10.0, 10.0),
            boundary="reflect",
            predator_enabled=True,
        ),
        seed=4,
    )
    sim.wall_flips_last_step = 0
    sim.predator_positions[:] = [[12.0, 4.0]]
    sim.predator_velocities[:] = [[3.0, 1.0]]

    sim._step_predator()

    assert sim.predator_positions[0, 0] <= 10.0
    assert sim.predator_velocities[0, 0] < 0.0
    assert sim.wall_flips_last_step == 0
    assert sim.metrics()["wall_collision_rate"] == 0.0


def test_invalid_leader_params_raise():
    with pytest.raises(ValueError):
        FlightParams(leader_enabled=True, leader_fraction=1.5)
    with pytest.raises(ValueError):
        FlightParams(leader_enabled=True, leader_follow_weight=-0.1)
    with pytest.raises(ValueError):
        FlightParams(leader_enabled=True, leader_waypoint_radius_fraction=0.0)
    with pytest.raises(ValueError):
        FlightParams(leader_enabled=True, leader_waypoint_speed=-1.0)


def test_perception_scale_multiplies_per_agent_perceptions():
    plain = FlightSimulation(FlightParams(n=10, dimensions=2), seed=1)
    scaled = FlightSimulation(
        FlightParams(n=10, dimensions=2, perception_scale=2.0), seed=1
    )
    np.testing.assert_allclose(scaled.perceptions, plain.perceptions * 2.0)
    with pytest.raises(ValueError):
        FlightParams(perception_scale=0.0)


def test_flight_params_rejects_overflowing_scaled_perception():
    with pytest.raises(ValueError, match="scaled perception must be finite"):
        FlightParams(
            n=2,
            dimensions=2,
            species_mode="mixed",
            perception_scale=1e308,
        )


def test_invalid_dimensions_and_boundary_raise():
    with pytest.raises(ValueError):
        FlightParams(dimensions=4)
    with pytest.raises(ValueError):
        FlightParams(boundary="teleport")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("boundary", 1, "boundary must be"),
        ("boundary", None, "boundary must be"),
        ("species_mode", 1, "species_mode must be"),
        ("species_mode", None, "species_mode must be"),
    ],
)
def test_flight_params_rejects_non_string_modes(field, value, message):
    with pytest.raises(ValueError, match=message):
        FlightParams(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("world_size", np.asarray(50.0)),
        ("world_size", np.asarray([[50.0, 50.0]])),
        ("target", np.asarray(1.0)),
        ("wind", np.asarray([[0.0, 0.0]])),
    ],
)
def test_flight_params_rejects_non_vector_numpy_shapes(field, value):
    with pytest.raises(ValueError, match=f"{field} must be a one-dimensional sequence"):
        FlightParams(**{field: value})


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"dt": float("nan")}, "dt must be finite"),
        ({"noise": float("inf")}, "noise must be finite"),
        ({"leader_waypoint_speed": 10**1000}, "leader_waypoint_speed must be finite"),
        ({"world_size": (20.0, float("nan"))}, "world_size values must be finite"),
        ({"world_size": (10**1000, 20.0)}, "world_size values must be finite"),
        ({"target": (0.0, float("inf"))}, "target values must be finite"),
        ({"target": (10**1000, 0.0)}, "target values must be finite"),
        ({"wind": (float("-inf"), 0.0)}, "wind values must be finite"),
    ],
)
def test_flight_params_reject_nonfinite_numeric_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        FlightParams(**kwargs)


@pytest.mark.parametrize(
    ("field", "value"),
    [("noise", "quiet"), ("mosquito_fraction", "0.5"), ("dt", None)],
)
def test_flight_params_rejects_nonnumeric_scalar_values(field, value):
    with pytest.raises(ValueError, match=f"{field} must be numeric"):
        FlightParams(**{field: value})


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n": 2.5}, "n must be an integer"),
        ({"n": True}, "n must be an integer"),
        ({"dimensions": 2.0}, "dimensions must be an integer"),
        ({"species_seed": 1.5}, "species_seed must be an integer"),
        ({"leader_seed": False}, "leader_seed must be an integer"),
    ],
)
def test_integer_flight_params_reject_non_integer_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        FlightParams(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"noise": True}, "noise must be numeric, not boolean"),
        ({"mosquito_fraction": False}, "mosquito_fraction must be numeric, not boolean"),
        ({"target": (True, 0.0)}, "target values must be numeric, not boolean"),
    ],
)
def test_numeric_flight_params_reject_boolean_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        FlightParams(**kwargs)


def test_boolean_feature_switches_remain_valid():
    params = FlightParams(predator_enabled=True, leader_enabled=False)
    assert params.predator_enabled
    assert not params.leader_enabled


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("predator_enabled", "false"),
        ("predator_enabled", 1),
        ("leader_enabled", None),
        ("leader_enabled", 0),
    ],
)
def test_boolean_feature_switches_reject_non_boolean_values(field, value):
    with pytest.raises(ValueError, match=f"{field} must be a boolean"):
        FlightParams(**{field: value})


def test_boolean_feature_switches_accept_numpy_booleans():
    params = FlightParams(
        predator_enabled=np.bool_(True),
        leader_enabled=np.bool_(False),
    )

    assert params.predator_enabled
    assert not params.leader_enabled


@pytest.mark.parametrize("seed", [1.5, True, "7"])
def test_simulation_rejects_non_integer_seed(seed):
    with pytest.raises(ValueError, match="seed must be an integer or None"):
        FlightSimulation(seed=seed)


def test_simulation_accepts_numpy_integer_seed():
    sim = FlightSimulation(seed=np.int64(7))
    assert sim.seed == 7


@pytest.mark.parametrize("params", [1, {}, "flight", object()])
def test_simulation_rejects_invalid_params_type(params):
    with pytest.raises(ValueError, match="params must be a FlightParams instance or None"):
        FlightSimulation(params=params)


def test_simulation_rejects_negative_seed_with_clear_error():
    with pytest.raises(ValueError, match="seed must be non-negative"):
        FlightSimulation(seed=-1)


@pytest.mark.parametrize(
    "field",
    ["separation_weight", "alignment_weight", "cohesion_weight", "target_weight"],
)
def test_flight_rejects_negative_steering_weights(field):
    with pytest.raises(ValueError, match="steering weights must be non-negative"):
        FlightParams(**{field: -0.01})
