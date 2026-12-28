import copy
from dataclasses import asdict
import json

import numpy as np
import pytest

from swarm_sim.boids import Boids, BoidsParams, pairwise_deltas
from swarm_sim.metrics import (
    nearest_neighbor_distances,
    neighbor_counts,
    polarization,
    summary,
)


def make_sim(**overrides) -> Boids:
    params = BoidsParams(n=40, perception=10.0, separation_radius=3.0, **overrides)
    return Boids(params, seed=42)


def test_boids_params_normalizes_numpy_integer_for_json_metadata():
    params = BoidsParams(n=np.int64(3))

    assert type(params.n) is int
    assert json.loads(json.dumps(asdict(params)))["n"] == 3


def test_pairwise_deltas_uses_shortest_torus_offset():
    positions = np.array([[1.0, 1.0], [99.0, 1.0]])
    delta = pairwise_deltas(positions, width=100.0, height=100.0)
    # From agent 0 to agent 1 the shortest way across the boundary is -2.
    assert delta[0, 1, 0] == pytest.approx(-2.0)
    assert delta[1, 0, 0] == pytest.approx(2.0)
    np.testing.assert_allclose(delta[0, 0], [0.0, 0.0])


def test_pairwise_deltas_are_antisymmetric_at_half_world_ties():
    positions = np.asarray([[0.0, 0.0], [5.0, 5.0]])

    delta = pairwise_deltas(positions, width=10.0, height=10.0)

    np.testing.assert_array_equal(delta[0, 1], [5.0, 5.0])
    np.testing.assert_array_equal(delta[1, 0], [-5.0, -5.0])


def test_pairwise_deltas_handles_large_finite_positions_without_overflow():
    positions = np.asarray([[1e308, -1e308], [-1e308, 1e308]])

    delta = pairwise_deltas(positions, width=10.0, height=10.0)

    assert np.all(np.isfinite(delta))
    assert np.all(np.abs(delta) <= 5.0)
    np.testing.assert_allclose(delta[0, 1], -delta[1, 0])
    np.testing.assert_array_equal(np.diagonal(delta, axis1=0, axis2=1), 0.0)


def test_nearest_neighbor_distances_returns_empty_for_empty_population():
    distances = nearest_neighbor_distances(
        np.empty((0, 2)),
        width=10.0,
        height=10.0,
    )

    assert distances.shape == (0,)
    assert distances.dtype == np.dtype(float)


def test_same_seed_is_reproducible():
    a, b = make_sim(), make_sim()
    for _ in range(20):
        a.step()
        b.step()
    np.testing.assert_allclose(a.positions, b.positions)
    np.testing.assert_allclose(a.velocities, b.velocities)


def test_speeds_stay_within_bounds():
    sim = make_sim()
    for _ in range(50):
        sim.step()
    speed = np.linalg.norm(sim.velocities, axis=1)
    assert (speed <= sim.params.max_speed + 1e-9).all()
    assert (speed >= sim.params.min_speed - 1e-9).all()


def test_positions_stay_inside_world():
    sim = make_sim()
    for _ in range(50):
        sim.step()
    size = np.array([sim.params.width, sim.params.height])
    assert ((0 <= sim.positions) & (sim.positions < size)).all()


def test_polarization_bounds():
    sim = make_sim()
    for _ in range(10):
        sim.step()
    phi = polarization(sim.velocities)
    assert 0.0 <= phi <= 1.0


@pytest.mark.parametrize("magnitude", [1e-300, 1e308])
def test_polarization_normalizes_extreme_finite_velocity_directions(magnitude):
    velocities = np.asarray(
        [[magnitude, magnitude], [magnitude / 2.0, magnitude / 2.0]]
    )

    assert polarization(velocities) == pytest.approx(1.0)


def test_polarization_extreme_opposite_velocities_cancel():
    velocities = np.asarray([[1e308, -1e308], [-1e308, 1e308]])

    assert polarization(velocities) == pytest.approx(0.0, abs=1e-15)


def test_invalid_params_raise():
    with pytest.raises(ValueError):
        BoidsParams(n=0)
    with pytest.raises(ValueError):
        BoidsParams(min_speed=3.0, max_speed=1.0)
    with pytest.raises(ValueError):
        BoidsParams(max_force=0.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n": True}, "n must be an integer"),
        ({"n": 2.5}, "n must be an integer"),
        ({"width": float("nan")}, "width must be finite"),
        ({"height": float("inf")}, "height must be finite"),
        ({"noise": float("-inf")}, "noise must be finite"),
        ({"max_speed": 10**1000}, "max_speed must be finite"),
        ({"noise": -0.1}, "noise must be non-negative"),
        ({"w_separation": -0.1}, "steering weights must be non-negative"),
        ({"w_alignment": -1.0}, "steering weights must be non-negative"),
        ({"w_cohesion": -0.5}, "steering weights must be non-negative"),
        ({"dt": "fast"}, "dt must be numeric"),
        ({"w_alignment": True}, "w_alignment must be numeric"),
    ],
)
def test_params_reject_non_numeric_and_non_finite_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        BoidsParams(**kwargs)


@pytest.mark.parametrize(
    ("positions", "width", "height", "message"),
    [
        ([[0.0], [1.0]], 10.0, 10.0, "positions must have shape"),
        ([[0.0, 0.0, 1.0]], 10.0, 10.0, "positions must have shape"),
        ([[float("nan"), 0.0]], 10.0, 10.0, "positions must contain only finite"),
        ([["not-a-coordinate", 0.0]], 10.0, 10.0, "positions must contain finite numeric"),
        ([[0.0, 0.0]], 0.0, 10.0, "width and height must be finite positive"),
        ([[0.0, 0.0]], 10.0, float("inf"), "width and height must be finite positive"),
        ([[0.0, 0.0]], "wide", 10.0, "width and height must be finite positive"),
        ([[0.0, 0.0]], True, 10.0, "width and height must be finite positive"),
        ([[0.0, 0.0]], 10.0, np.bool_(True), "width and height must be finite positive"),
        ([[10**1000, 0.0]], 10.0, 10.0, "positions must contain finite numeric"),
        ([[0.0, 0.0]], 10**1000, 10.0, "width and height must be finite positive"),
    ],
)
def test_pairwise_deltas_rejects_invalid_inputs(positions, width, height, message):
    with pytest.raises(ValueError, match=message):
        pairwise_deltas(positions, width, height)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("positions", np.zeros((1, 2)), "must have shape"),
        ("velocities", np.zeros((1, 2)), "must have shape"),
        ("positions", [[0.0, 0.0], [1.0, 1.0]], "must have shape"),
        ("positions", np.asarray([[np.inf, 0.0], [0.0, 0.0]]), "must be finite"),
        ("velocities", np.asarray([[np.nan, 0.0], [0.0, 0.0]]), "must be finite"),
        (
            "positions",
            np.asarray([["invalid", 0.0], [0.0, 0.0]], dtype=object),
            "must be finite",
        ),
        ("velocities", np.zeros((2, 2), dtype=np.int64), "floating-point dtype"),
    ],
)
def test_step_rejects_invalid_mutated_state_without_advancing(field, value, message):
    sim = Boids(BoidsParams(n=2), seed=2)
    setattr(sim, field, value)

    with pytest.raises(ValueError, match=message):
        sim.step()

    assert sim.steps == 0


def test_metrics_keep_large_finite_velocity_norms_stable():
    sim = Boids(BoidsParams(n=2), seed=4)
    sim.velocities[:] = [[1e200, 0.0], [0.0, 1e200]]

    metrics = summary(sim)

    assert metrics["polarization"] == pytest.approx(np.sqrt(0.5))
    assert metrics["mean_speed"] == pytest.approx(1e200)


def test_polarization_respects_unit_interval_under_rounding():
    heading = np.asarray([-0.6414703941072214, 2.000416546342423])
    velocities = np.repeat(heading[None, :], 7, axis=0)

    value = polarization(velocities)

    assert value == 1.0
    assert 0.0 <= value <= 1.0


def test_summary_mean_speed_stays_finite_when_one_agent_norm_overflows():
    sim = Boids(BoidsParams(n=2), seed=4)
    sim.velocities[:] = [[1.7e308, 1.7e308], [0.0, 0.0]]

    mean_speed = summary(sim)["mean_speed"]

    assert mean_speed == pytest.approx(np.sqrt(2.0) * 0.5 * 1.7e308)


def test_step_clamps_large_finite_speeds_without_losing_direction():
    sim = Boids(
        BoidsParams(n=2, noise=0.0, min_speed=1.0, max_speed=2.0),
        seed=4,
    )
    sim.positions[:] = [[10.0, 10.0], [90.0, 90.0]]
    sim.velocities[:] = [[1e200, 1e200], [0.0, -1e200]]

    sim.step()

    speeds = np.hypot.reduce(np.abs(sim.velocities), axis=1)
    np.testing.assert_allclose(speeds, [2.0, 2.0])
    np.testing.assert_allclose(sim.velocities[0] / sim.velocities[0, 0], [1.0, 1.0])
    assert sim.velocities[1, 1] < 0.0


def test_step_clamps_speed_when_finite_components_have_overflowing_norm():
    sim = Boids(
        BoidsParams(n=1, noise=0.0, min_speed=1.0, max_speed=2.0),
        seed=4,
    )
    sim.velocities[:] = [[1.7e308, 1.7e308]]

    sim.step()

    speed = np.hypot.reduce(np.abs(sim.velocities[0]))
    assert speed == pytest.approx(2.0)
    assert sim.velocities[0, 0] > 0.0
    assert sim.velocities[0, 1] > 0.0


def test_step_restores_minimum_speed_for_stationary_and_tiny_agents():
    params = BoidsParams(
        n=2,
        perception=1.0,
        noise=0.0,
        min_speed=1.0,
        max_speed=2.0,
    )
    first = Boids(params, seed=12)
    second = Boids(params, seed=12)
    for sim in (first, second):
        sim.positions[:] = [[10.0, 10.0], [90.0, 90.0]]
        sim.velocities[:] = [[0.0, 0.0], [1e-15, 0.0]]

    first.step()
    second.step()

    speeds = np.hypot.reduce(np.abs(first.velocities), axis=1)
    np.testing.assert_allclose(speeds, [1.0, 1.0])
    np.testing.assert_array_equal(first.velocities, second.velocities)
    np.testing.assert_array_equal(first.positions, second.positions)


def test_step_overflow_leaves_state_and_rng_unchanged():
    sim = Boids(
        BoidsParams(n=1, dt=1e308, noise=0.0, min_speed=1.0, max_speed=2.0),
        seed=17,
    )
    sim.positions[:] = [[10.0, 20.0]]
    sim.velocities[:] = [[2.0, 0.0]]
    original_positions = sim.positions.copy()
    original_velocities = sim.velocities.copy()
    original_rng_state = copy.deepcopy(sim.rng.bit_generator.state)

    with pytest.raises(ValueError, match="step would produce non-finite positions"):
        sim.step()

    np.testing.assert_array_equal(sim.positions, original_positions)
    np.testing.assert_array_equal(sim.velocities, original_velocities)
    assert sim.rng.bit_generator.state == original_rng_state
    assert sim.steps == 0


@pytest.mark.parametrize(
    ("velocities", "message"),
    [
        (np.empty((0, 2)), "non-empty shape"),
        (np.zeros((2, 3)), "non-empty shape"),
        (np.asarray([[np.nan, 0.0]]), "only finite"),
        ([["fast", 0.0]], "finite numeric 2D vectors"),
    ],
)
def test_polarization_rejects_invalid_velocity_arrays(velocities, message):
    with pytest.raises(ValueError, match=message):
        polarization(velocities)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("positions", np.zeros((1, 2)), "must have shape"),
        ("velocities", np.zeros((3, 2)), "must have shape"),
        ("positions", np.asarray([[np.nan, 0.0], [0.0, 0.0]]), "must be finite"),
        ("velocities", np.asarray([[np.inf, 0.0], [0.0, 0.0]]), "must be finite"),
        (
            "velocities",
            np.asarray([["invalid", 0.0], [0.0, 0.0]], dtype=object),
            "must be finite",
        ),
    ],
)
def test_summary_rejects_invalid_simulation_state(field, value, message):
    sim = Boids(BoidsParams(n=2), seed=2)
    setattr(sim, field, value)

    with pytest.raises(ValueError, match=message):
        summary(sim)


def test_summary_rejects_list_state_with_value_error():
    sim = Boids(BoidsParams(n=2), seed=4)
    sim.velocities = [[1.0, 0.0], [0.0, 1.0]]

    with pytest.raises(ValueError, match="positions and velocities must have shape"):
        summary(sim)


def test_single_agent_nearest_neighbor_distance_is_undefined_not_infinite():
    distances = nearest_neighbor_distances(
        np.asarray([[2.0, 3.0]]),
        width=10.0,
        height=10.0,
    )

    assert distances.shape == (1,)
    assert np.isnan(distances[0])


def test_single_agent_summary_reports_undefined_mean_nearest_distance():
    metrics = summary(Boids(BoidsParams(n=1), seed=0))

    assert np.isnan(metrics["mean_nn_distance"])


def test_summary_computes_pairwise_distances_once_for_neighbor_metrics(monkeypatch):
    sim = Boids(BoidsParams(n=4), seed=17)
    expected_nearest = nearest_neighbor_distances(
        sim.positions, sim.params.width, sim.params.height
    ).mean()
    expected_neighbors = neighbor_counts(sim).mean()
    original = sim.pairwise_deltas
    calls = 0

    def counted_pairwise_deltas():
        nonlocal calls
        calls += 1
        return original()

    monkeypatch.setattr(sim, "pairwise_deltas", counted_pairwise_deltas)

    metrics = summary(sim)

    assert calls == 1
    assert metrics["mean_nn_distance"] == pytest.approx(expected_nearest)
    assert metrics["mean_neighbors"] == pytest.approx(expected_neighbors)


def test_large_finite_pairwise_distances_do_not_overflow_metric_calculations():
    sim = Boids(
        BoidsParams(
            n=2,
            width=1e201,
            height=1e201,
            perception=1.5e200,
        ),
        seed=0,
    )
    sim.positions[:] = [[0.0, 0.0], [1e200, 1e200]]

    distances = nearest_neighbor_distances(
        sim.positions,
        sim.params.width,
        sim.params.height,
    )

    np.testing.assert_allclose(distances, [np.sqrt(2) * 1e200] * 2)
    np.testing.assert_array_equal(neighbor_counts(sim), [1, 1])
    assert summary(sim)["mean_nn_distance"] == pytest.approx(np.sqrt(2) * 1e200)


def test_mean_nearest_neighbor_distance_avoids_overflowing_sum():
    sim = Boids(
        BoidsParams(n=2, width=1.7e308, height=1.7e308),
        seed=0,
    )
    sim.positions[:] = [[0.0, 0.0], [0.85e308, 0.85e308]]

    metrics = summary(sim)

    expected = np.sqrt(2.0) * 0.85e308
    assert np.isfinite(metrics["mean_nn_distance"])
    assert metrics["mean_nn_distance"] == pytest.approx(expected)


@pytest.mark.parametrize("params", [1, {}, "boids", object()])
def test_boids_constructor_rejects_invalid_params_type(params):
    with pytest.raises(ValueError, match="params must be a BoidsParams instance or None"):
        Boids(params=params)


@pytest.mark.parametrize("seed", [1.5, True, "7"])
def test_boids_constructor_rejects_non_integer_seed(seed):
    with pytest.raises(ValueError, match="seed must be an integer or None"):
        Boids(seed=seed)


def test_boids_constructor_rejects_negative_seed():
    with pytest.raises(ValueError, match="seed must be non-negative"):
        Boids(seed=-1)


def test_boids_constructor_accepts_numpy_integer_seed():
    sim = Boids(seed=np.int64(7))

    assert sim.rng.bit_generator is not None
