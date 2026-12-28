import pytest

import swarm_sim.species as species_module
from swarm_sim.species import FLY, MOSQUITO, PROFILES, SpeciesProfile, assign_species


def test_profiles_encode_distinct_fly_and_mosquito_archetypes():
    assert set(PROFILES) == {"fly", "mosquito"}
    # Mosquito: slender body, long abdomen, narrow long wings, long legs.
    assert MOSQUITO.thorax_radii[1] < FLY.thorax_radii[1]
    assert MOSQUITO.abdomen_length > FLY.abdomen_length
    assert MOSQUITO.wing_span > FLY.wing_span
    assert MOSQUITO.wing_chord < FLY.wing_chord
    assert MOSQUITO.leg_length > FLY.leg_length
    assert MOSQUITO.flap_frequency_hz > FLY.flap_frequency_hz
    # Flight hypotheses: mosquito archetype is slower and turns more gently.
    assert MOSQUITO.max_speed < FLY.max_speed
    assert MOSQUITO.max_turn_rate < FLY.max_turn_rate
    assert MOSQUITO.perception < FLY.perception
    # Procedural texture hypotheses differ per species.
    assert MOSQUITO.abdomen_band_color != FLY.abdomen_band_color
    assert MOSQUITO.abdomen_band_scale > 0 and FLY.abdomen_band_scale > 0
    assert MOSQUITO.thorax_stripe_color != FLY.thorax_stripe_color


def test_assignment_modes_are_deterministic():
    assert all(assign_species(i, mode="fly") == "fly" for i in range(20))
    assert all(assign_species(i, mode="mosquito") == "mosquito" for i in range(20))
    mixed = [assign_species(i, seed=3) for i in range(50)]
    assert mixed == [assign_species(i, seed=3) for i in range(50)]
    assert "fly" in mixed and "mosquito" in mixed


@pytest.mark.parametrize(
    ("fraction", "expected"),
    [(0.0, "fly"), (1.0, "mosquito")],
)
def test_assignment_fraction_endpoints_do_not_depend_on_phase(
    monkeypatch, fraction, expected
):
    monkeypatch.setattr(
        species_module,
        "deterministic_phase",
        lambda *_args: pytest.fail("endpoint assignments must not need a phase"),
    )

    assert assign_species(7, mosquito_fraction=fraction, seed=11) == expected


def test_species_profile_freezes_mutable_vector_inputs():
    body_color = list(FLY.body_color)
    profile = SpeciesProfile(**{**FLY.__dict__, "body_color": body_color})

    body_color[0] = 0.99

    assert profile.body_color == FLY.body_color
    assert isinstance(profile.body_color, tuple)


def test_species_profile_trims_name_for_canonical_species_keys():
    profile = SpeciesProfile(**{**FLY.__dict__, "name": "  fly  "})

    assert profile.name == "fly"


def test_invalid_species_arguments_raise():
    with pytest.raises(ValueError):
        assign_species(1, mode="bee")
    with pytest.raises(ValueError):
        assign_species(1, mosquito_fraction=1.5)
    with pytest.raises(ValueError):
        SpeciesProfile(**{**FLY.__dict__, "wing_span": 0.0})
    with pytest.raises(ValueError):
        SpeciesProfile(**{**FLY.__dict__, "wing_alpha": 0.0})


@pytest.mark.parametrize("mode", [None, 1, [], {}])
def test_assignment_rejects_non_string_modes(mode):
    with pytest.raises(ValueError, match="mode must be 'mixed', 'fly', or 'mosquito'"):
        assign_species(0, mode=mode)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mosquito_fraction": float("nan")}, "mosquito_fraction must be finite"),
        ({"mosquito_fraction": 10**1000}, "mosquito_fraction must be finite"),
        ({"mosquito_fraction": True}, "mosquito_fraction must be numeric"),
        ({"mosquito_fraction": "0.5"}, "mosquito_fraction must be numeric"),
        ({"agent_id": -1}, "agent_id must be non-negative"),
        ({"agent_id": 1.5}, "agent_id must be an integer"),
        ({"seed": -1}, "seed must be non-negative"),
        ({"seed": True}, "seed must be an integer"),
    ],
)
def test_assignment_rejects_invalid_numeric_inputs(kwargs, message):
    with pytest.raises(ValueError, match=message):
        assign_species(**{"agent_id": 0, **kwargs})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("body_scale", float("nan"), "body_scale must be finite"),
        ("max_speed", float("inf"), "max_speed must be finite"),
        ("body_scale", 10**1000, "body_scale must be finite"),
        ("thorax_radii", (0.2, float("nan"), 0.1), "thorax_radii values must be finite"),
        ("eye_offset", (0.1, 10**1000, 0.2), "eye_offset values must be finite"),
        ("eye_offset", (0.1, 0.2), "eye_offset must contain exactly three values"),
        ("head_radii", 0.2, "head_radii must contain exactly three values"),
        ("wing_color", (0.2, 1.2, 0.4), "wing_color must contain three channels"),
        ("body_color", (0.2, -0.1, 0.4), "body_color must contain three channels"),
        ("name", " ", "species name must be a non-empty string"),
    ],
)
def test_species_profile_rejects_invalid_numeric_and_color_values(field, value, message):
    with pytest.raises(ValueError, match=message):
        SpeciesProfile(**{**FLY.__dict__, field: value})
