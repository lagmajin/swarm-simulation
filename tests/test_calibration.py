import math

import numpy as np
import pytest

from swarm_sim.calibration import (
    compare_to_profiles,
    estimate_species_stats,
    load_trajectory,
)


def write_circle_trajectory(path, *, with_velocity=True, with_species=True):
    """Two agents on circles: fly speed 2.0 at 0.5 rad/s, mosquito 1.0 at 1.0 rad/s."""
    rows = ["step,time,agent_id," + ("species," if with_species else "") + "x,y" + (",v_x,v_y" if with_velocity else "")]
    dt = 0.1
    for step in range(41):
        t = step * dt
        for agent_id, species, speed, rate, radius in (
            (0, "fly", 2.0, 0.5, 4.0),
            (1, "mosquito", 1.0, 1.0, 1.0),
        ):
            angle = rate * t
            # Fixed centres 10 units apart so nearest-neighbour distance varies;
            # turn-rate/speed recovery does not depend on the centres.
            cx = 0.0 if agent_id == 0 else 10.0
            x = cx + radius * math.cos(angle)
            y = radius * math.sin(angle)
            fields = [str(step), f"{t:.2f}", str(agent_id)]
            if with_species:
                fields.append(species)
            fields += [f"{x:.6f}", f"{y:.6f}"]
            if with_velocity:
                fields += [f"{-speed * math.sin(angle):.6f}", f"{speed * math.cos(angle):.6f}"]
            rows.append(",".join(fields))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_estimates_speed_and_turn_rate(tmp_path):
    path = tmp_path / "circles.csv"
    write_circle_trajectory(path)
    data = load_trajectory(path)
    stats = estimate_species_stats(data)
    assert stats["fly"]["speed_mean"] == pytest.approx(2.0, abs=0.05)
    assert stats["mosquito"]["speed_mean"] == pytest.approx(1.0, abs=0.05)
    assert stats["fly"]["turn_rate_mean"] == pytest.approx(0.5, abs=0.05)
    assert stats["mosquito"]["turn_rate_mean"] == pytest.approx(1.0, abs=0.05)
    comparisons = compare_to_profiles(stats)
    assert {row["species"] for row in comparisons} == {"fly", "mosquito"}
    fly_speed = next(
        row for row in comparisons if row["species"] == "fly" and row["metric"] == "speed_p95"
    )
    assert fly_speed["estimate"] == pytest.approx(2.0, abs=0.05)


def test_trajectory_loader_skips_blank_rows_but_rejects_incomplete_rows(tmp_path):
    path = tmp_path / "blank_rows.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,1,2,0,0\n"
        "\n"
        "   ,   ,   ,   ,   ,   ,   ,   \n"
        "1,1.0,0,fly,2,2,1,0\n",
        encoding="utf-8",
    )

    data = load_trajectory(path)
    assert data.steps == [0, 1]

    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,1,2,0,0\n"
        "1,1.0,0,fly,2,2,1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different number of values"):
        load_trajectory(path)


def test_velocities_derived_from_positions_when_missing(tmp_path):
    path = tmp_path / "circles.csv"
    write_circle_trajectory(path, with_velocity=False)
    data = load_trajectory(path)
    assert data.velocity_derived
    stats = estimate_species_stats(data)
    assert stats["fly"]["speed_mean"] == pytest.approx(2.0, abs=0.1)
    final_step = max(data.steps)
    final_velocity = data.frames[final_step][0][1]
    assert np.linalg.norm(final_velocity) == pytest.approx(2.0, abs=0.1)


def test_derived_velocity_rejects_overflowing_finite_position_difference(tmp_path):
    path = tmp_path / "overflowing_displacement.csv"
    path.write_text(
        "step,time,agent_id,species,x,y\n"
        "0,0.0,0,fly,-1.7e308,0\n"
        "1,1.0,0,fly,1.7e308,0\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match="cannot derive finite velocity for agent 0 at step 0"
    ):
        load_trajectory(path)


def test_loader_rejects_unrepresentable_interval_between_finite_times(tmp_path):
    path = tmp_path / "overflowing_time_interval.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,-1.7e308,0,fly,0,0,1,0\n"
        "1,1.7e308,0,fly,1,0,1,0\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match="time interval between step 0 and step 1 must be finite"
    ):
        load_trajectory(path)


def test_loader_rejects_overflowing_sparse_agent_observation_interval(tmp_path):
    path = tmp_path / "overflowing_agent_interval.csv"
    path.write_text(
        "step,time,agent_id,species,x,y\n"
        "0,-1.7e308,0,fly,0,0\n"
        "1,0,1,fly,0,0\n"
        "2,1.7e308,0,fly,1,0\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="time interval between samples for agent 0 at steps 0 and 2 must be finite",
    ):
        load_trajectory(path)


def test_wrap_uses_shortest_displacement_for_derived_velocity(tmp_path):
    path = tmp_path / "wrapped_crossing.csv"
    path.write_text(
        "step,time,agent_id,species,x,y\n"
        "0,0.0,0,fly,9,5\n"
        "1,0.5,0,fly,1,5\n",
        encoding="utf-8",
    )
    data = load_trajectory(path)

    straight_stats = estimate_species_stats(data)
    wrapped_stats = estimate_species_stats(
        data, wrap=True, world_size=np.asarray([10.0, 10.0])
    )

    assert straight_stats["fly"]["speed_mean"] == pytest.approx(16.0)
    assert wrapped_stats["fly"]["speed_mean"] == pytest.approx(4.0)
    assert wrapped_stats["fly"]["acceleration_mean"] == pytest.approx(0.0)


def test_single_sample_velocity_derivation_stays_zero(tmp_path):
    path = tmp_path / "single.csv"
    path.write_text(
        "step,time,agent_id,species,x,y\n0,0.0,0,fly,1.0,2.0\n",
        encoding="utf-8",
    )
    data = load_trajectory(path)
    assert np.allclose(data.frames[0][0][1], np.zeros(2))
    assert data.dt is None


def test_assume_species_when_column_missing(tmp_path):
    path = tmp_path / "circles.csv"
    write_circle_trajectory(path, with_species=False)
    with pytest.raises(ValueError, match="species"):
        load_trajectory(path)
    data = load_trajectory(path, assume_species="fly")
    assert set(data.species_by_agent.values()) == {"fly"}


def test_loader_accepts_utf8_bom_in_csv_header(tmp_path):
    path = tmp_path / "bom_trajectory.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,1.0,2.0,0.5,0.0\n",
        encoding="utf-8-sig",
    )

    data = load_trajectory(path)

    assert data.steps == [0]
    assert data.species_by_agent == {0: "fly"}
    np.testing.assert_allclose(data.frames[0][0][0], [1.0, 2.0])


def test_loader_trims_whitespace_around_csv_header_names(tmp_path):
    path = tmp_path / "spaced_header.csv"
    path.write_text(
        " step , time , agent_id , species , x , y , v_x , v_y \n"
        "0,0.0,0,fly,1.0,2.0,0.5,0.0\n",
        encoding="utf-8",
    )

    data = load_trajectory(path)

    assert data.steps == [0]
    assert data.species_by_agent == {0: "fly"}
    np.testing.assert_allclose(data.frames[0][0][0], [1.0, 2.0])


def test_loader_reports_missing_trajectory_path(tmp_path):
    path = tmp_path / "missing_trajectory.csv"

    with pytest.raises(
        ValueError, match=r"cannot read trajectory .*missing_trajectory\.csv"
    ):
        load_trajectory(path)


@pytest.mark.parametrize(
    "content",
    [
        b"\xff, time, agent_id, species, x, y\n",
        b"step,time,agent_id,species,x,y,v_x,v_y\n0,0.0,0,fly,\xff,2,0,0\n",
    ],
)
def test_loader_reports_invalid_utf8_as_trajectory_value_error(tmp_path, content):
    path = tmp_path / "invalid_encoding.csv"
    path.write_bytes(content)

    with pytest.raises(ValueError, match="invalid_encoding.csv is not valid UTF-8"):
        load_trajectory(path)


def test_assume_species_must_not_be_empty(tmp_path):
    path = tmp_path / "circles.csv"
    write_circle_trajectory(path, with_species=False)
    with pytest.raises(ValueError, match="assume_species must be a non-empty string"):
        load_trajectory(path, assume_species="  ")


@pytest.mark.parametrize("assume_species", [0, False, ["fly"]])
def test_assume_species_rejects_non_string_values(tmp_path, assume_species):
    path = tmp_path / "circles.csv"
    write_circle_trajectory(path, with_species=False)

    with pytest.raises(ValueError, match="assume_species must be a non-empty string"):
        load_trajectory(path, assume_species=assume_species)


def test_empty_species_value_requires_explicit_assumption(tmp_path):
    path = tmp_path / "empty_species.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n0,0.0,0,,1,2,0,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="row 2 has an empty species"):
        load_trajectory(path)
    assert set(load_trajectory(path, assume_species="mosquito").species_by_agent.values()) == {
        "mosquito"
    }


def test_nearest_neighbour_on_grid(tmp_path):
    path = tmp_path / "grid.csv"
    rows = ["step,time,agent_id,species,x,y,v_x,v_y"]
    for step in range(3):
        for agent_id in range(4):
            x = (agent_id % 2) * 3.0
            y = (agent_id // 2) * 3.0
            rows.append(f"{step},{step * 0.1:.1f},{agent_id},fly,{x},{y},1.0,0.0")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    stats = estimate_species_stats(load_trajectory(path))
    assert stats["fly"]["nearest_neighbor_mean"] == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("header", "rows", "message"),
    [
        (
            "step,time,agent_id,species,x,y,v_x,v_y",
            "0,0.0,0,fly,1,2,0,0\n0,0.0,0,fly,3,4,0,0",
            "duplicate sample",
        ),
        (
            "step,time,agent_id,species,x,y,v_x,v_y",
            "0,0.0,0,fly,1,2,0,0\n0,0.1,1,fly,3,4,0,0",
            "inconsistent times",
        ),
        (
            "step,time,agent_id,species,x,y,v_x,v_y",
            "0,0.0,0,fly,1,2,0,0\n1,0.1,0,mosquito,3,4,0,0",
            "inconsistent species",
        ),
        (
            "step,time,agent_id,species,x,y,v_x,v_y",
            "0,nan,0,fly,1,2,0,0",
            "non-finite numeric time",
        ),
        (
            "step,time,agent_id,species,x,y,v_x,v_y",
            "0,0.0,0,fly,nan,2,0,0",
            "non-finite numeric x",
        ),
    ],
)
def test_loader_rejects_ambiguous_or_nonfinite_rows(tmp_path, header, rows, message):
    path = tmp_path / "invalid.csv"
    path.write_text(f"{header}\n{rows}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_trajectory(path)


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            "0,0.1,0,fly,1,2,0,0\n1,0.0,0,fly,2,3,0,0",
            "time must increase with step",
        ),
        (
            "0,0.0,0,fly,1,2,0,0\n1,0.0,0,fly,2,3,0,0",
            "time must increase with step",
        ),
    ],
)
def test_loader_rejects_nonincreasing_time_across_steps(tmp_path, rows, message):
    path = tmp_path / "nonincreasing_time.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n" + rows + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        load_trajectory(path)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("not-an-int,0.0,0,fly,1,2,0,0", "row 2 has invalid integer step"),
        ("0,0.0,agent-x,fly,1,2,0,0", "row 2 has invalid integer agent_id"),
        ("0.5,0.0,0,fly,1,2,0,0", "row 2 has invalid integer step"),
    ],
)
def test_loader_reports_row_for_invalid_integer_fields(tmp_path, row, message):
    path = tmp_path / "invalid_integer.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n" + row + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        load_trajectory(path)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("0,not-a-number,0,fly,1,2,0,0", "row 2 has invalid numeric time"),
        ("0,0.0,0,fly,not-a-number,2,0,0", "row 2 has invalid numeric x"),
        ("0,0.0,0,fly,1,2,0,not-a-number", "row 2 has invalid numeric v_y"),
    ],
)
def test_loader_reports_row_and_column_for_invalid_numeric_fields(tmp_path, row, message):
    path = tmp_path / "invalid_numeric.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n" + row + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        load_trajectory(path)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("-1,0.0,0,fly,1,2,0,0", "row 2 has negative step"),
        ("0,0.0,-1,fly,1,2,0,0", "row 2 has negative agent_id"),
    ],
)
def test_loader_rejects_negative_step_and_agent_id(tmp_path, row, message):
    path = tmp_path / "negative_index.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n" + row + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        load_trajectory(path)


@pytest.mark.parametrize(
    ("header", "message"),
    [
        (
            "step,time,agent_id,species,x,y,x",
            "trajectory header contains duplicate columns",
        ),
        (
            "step, step ,agent_id,species,x,y",
            "trajectory header contains duplicate columns",
        ),
        (
            "step,time,agent_id,species,x,,y",
            "trajectory header contains an empty column name",
        ),
        ("", "trajectory header contains an empty column name"),
    ],
)
def test_loader_rejects_malformed_headers(tmp_path, header, message):
    path = tmp_path / "malformed_header.csv"
    path.write_text(header + "\n0,0.0,0,fly,1,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_trajectory(path)


@pytest.mark.parametrize(
    "row",
    [
        "0,0.0,0,fly,1,2",  # too few fields
        "0,0.0,0,fly,1,2,0,0,unexpected",  # too many fields
    ],
)
def test_loader_rejects_rows_with_wrong_number_of_values(tmp_path, row):
    path = tmp_path / "wrong_width.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n" + row + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="row 2 has a different number of values"):
        load_trajectory(path)


@pytest.mark.parametrize(
    ("header", "row", "missing"),
    [
        ("step,time,agent_id,species,x,y,v_x", "0,0.0,0,fly,1,2,0", "v_y"),
        (
            "step,time,agent_id,species,x,y,z,v_x,v_y",
            "0,0.0,0,fly,1,2,3,0,0",
            "v_z",
        ),
    ],
)
def test_loader_rejects_partial_velocity_columns(tmp_path, header, row, missing):
    path = tmp_path / "partial_velocity.csv"
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=missing):
        load_trajectory(path)


def test_rate_estimates_use_each_agents_actual_elapsed_time(tmp_path):
    path = tmp_path / "irregular.csv"
    rows = [
        "step,time,agent_id,species,x,y,v_x,v_y",
        "0,0.0,0,fly,0,0,1,0",
        "1,0.1,1,fly,5,5,1,0",
        "2,0.3,0,fly,1,1,0,1",
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    stats = estimate_species_stats(load_trajectory(path))
    assert stats["fly"]["turn_rate_mean"] == pytest.approx((math.pi / 2) / 0.3)
    assert stats["fly"]["acceleration_mean"] == pytest.approx(math.sqrt(2) / 0.3)


def test_statistics_keep_finite_extreme_velocity_norms(tmp_path):
    path = tmp_path / "large_velocity.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,0,0,1e308,0\n"
        "1,1.0,0,fly,1,0,0,1e308\n",
        encoding="utf-8",
    )

    stats = estimate_species_stats(load_trajectory(path))

    assert stats["fly"]["speed_median"] == pytest.approx(1e308)
    assert stats["fly"]["speed_mean"] == pytest.approx(1e308)
    assert stats["fly"]["turn_rate_mean"] == pytest.approx(math.pi / 2)
    assert stats["fly"]["acceleration_mean"] == pytest.approx(math.sqrt(2) * 1e308)


def test_turn_rate_preserves_extreme_velocity_directions(tmp_path):
    path = tmp_path / "overflowing_velocity_norm.csv"
    path.write_text(
        "step,time,agent_id,species,x,y,v_x,v_y\n"
        "0,0.0,0,fly,0,0,1.7e308,1.7e308\n"
        "1,1.0,0,fly,0,0,1.7e308,0\n",
        encoding="utf-8",
    )

    stats = estimate_species_stats(load_trajectory(path))

    assert stats["fly"]["turn_rate_mean"] == pytest.approx(math.pi / 4)
    assert math.isinf(stats["fly"]["speed_median"])
    assert math.isinf(stats["fly"]["speed_p95"])


def test_neighbour_subsampling_uses_full_requested_agent_budget(tmp_path):
    path = tmp_path / "five_agents.csv"
    rows = ["step,time,agent_id,species,x,y,v_x,v_y"]
    for agent_id in range(5):
        rows.append(f"0,0.0,{agent_id},fly,{agent_id},0,1,0")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    stats = estimate_species_stats(load_trajectory(path), max_agents_nn=4)
    assert stats["fly"]["nearest_neighbor_n"] == 4


def test_single_frame_subsample_uses_middle_frame(tmp_path):
    path = tmp_path / "varying_neighbour_distance.csv"
    rows = ["step,time,agent_id,species,x,y,v_x,v_y"]
    distances = (1.0, 3.0, 5.0)
    for step, distance in enumerate(distances):
        rows.append(f"{step},{step},0,fly,0,0,1,0")
        rows.append(f"{step},{step},1,fly,{distance},0,1,0")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    stats = estimate_species_stats(load_trajectory(path), max_frames=1)
    assert stats["fly"]["nearest_neighbor_mean"] == pytest.approx(3.0)
    assert stats["fly"]["nearest_neighbor_n"] == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_frames": -1}, "max_frames must be a non-negative integer"),
        ({"max_frames": 1.5}, "max_frames must be a non-negative integer"),
        ({"max_frames": True}, "max_frames must be a non-negative integer"),
        ({"max_agents_nn": -1}, "max_agents_nn must be a non-negative integer"),
        ({"max_agents_nn": 2.5}, "max_agents_nn must be a non-negative integer"),
        ({"max_agents_nn": False}, "max_agents_nn must be a non-negative integer"),
        ({"wrap": "false"}, "wrap must be a boolean"),
        ({"wrap": True}, "world_size is required when wrap is enabled"),
        ({"wrap": True, "world_size": 10.0}, "world_size must be a one-dimensional sequence"),
        ({"wrap": True, "world_size": np.asarray([[10.0, 10.0]])}, "world_size must be a one-dimensional sequence"),
        ({"wrap": True, "world_size": (10.0,)}, "world_size must have 2 values"),
        ({"wrap": True, "world_size": (10.0, 0.0)}, "finite and positive"),
        ({"wrap": True, "world_size": (10.0, float("inf"))}, "finite and positive"),
        ({"wrap": True, "world_size": (10.0, "10")}, "finite and positive"),
        ({"wrap": True, "world_size": (10.0, True)}, "finite and positive"),
    ],
)
def test_estimator_rejects_invalid_subsampling_and_wrap_options(tmp_path, kwargs, message):
    path = tmp_path / "circles.csv"
    write_circle_trajectory(path)
    with pytest.raises(ValueError, match=message):
        estimate_species_stats(load_trajectory(path), **kwargs)
