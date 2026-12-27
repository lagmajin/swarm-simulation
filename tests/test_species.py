import pytest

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


def test_invalid_species_arguments_raise():
    with pytest.raises(ValueError):
        assign_species(1, mode="bee")
    with pytest.raises(ValueError):
        assign_species(1, mosquito_fraction=1.5)
    with pytest.raises(ValueError):
        SpeciesProfile(**{**FLY.__dict__, "wing_span": 0.0})
    with pytest.raises(ValueError):
        SpeciesProfile(**{**FLY.__dict__, "wing_alpha": 0.0})
