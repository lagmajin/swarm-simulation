import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from swarm_sim.calibration import load_trajectory

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_mosquito_trajectories.py"
spec = importlib.util.spec_from_file_location("convert_mosquito", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def write_source(path):
    rows = ["id,datetime,x_cm,y_cm,z_cm,speed_mps,acceleration_mps2,distance_cm"]
    samples = [
        ("a", "2025-01-31 17:00:00.000000", 0.0, 0.0, 100.0, 1.0, 0.0, 0.0),
        ("a", "2025-01-31 17:00:00.010000", 1.0, 0.0, 100.0, 1.0, 0.0, 0.0),
        ("a", "2025-01-31 17:00:00.020000", 2.0, 0.0, 100.0, 1.0, 0.0, 0.0),
        ("b", "2025-01-31 17:00:00.000000", 500.0, 0.0, 100.0, 0.0, 0.0, 0.0),
        ("b", "2025-01-31 17:00:00.010000", 500.0, 0.0, 100.0, 0.0, 0.0, 0.0),
        ("b", "2025-01-31 17:00:00.020000", 500.0, 0.0, 100.0, 0.0, 0.0, 0.0),
    ]
    for row in samples:
        rows.append(",".join(str(value) for value in row))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_source_with_gap(path):
    rows = ["id,datetime,x_cm,y_cm,z_cm,speed_mps,acceleration_mps2,distance_cm"]
    samples = [
        ("a", "2025-01-31 17:00:00.000000", 0.0, 0.0, 100.0, 1.0, 0.0, 0.0),
        ("a", "2025-01-31 17:00:00.010000", 1.0, 0.0, 100.0, 1.0, 0.0, 0.0),
        ("a", "2025-01-31 17:00:00.020000", 2.0, 0.0, 100.0, 1.0, 0.0, 0.0),
        ("c", "2025-01-31 17:00:00.000000", 900.0, 0.0, 100.0, 0.0, 0.0, 0.0),
        ("c", "2025-01-31 17:00:00.010000", 900.1, 0.0, 100.0, 0.0, 0.0, 0.0),
        ("c", "2025-01-31 17:00:00.060000", 900.2, 0.0, 100.0, 0.0, 0.0, 0.0),
    ]
    for row in samples:
        rows.append(",".join(str(value) for value in row))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_conversion_produces_loadable_trajectory(tmp_path):
    source = tmp_path / "mosquito.csv"
    write_source(source)
    output = tmp_path / "converted_mosquito.csv"
    provenance = module.convert_source(source, output)
    assert provenance["rows_written"] == 6
    assert provenance["agents_written"] == 2
    assert provenance["regular_dt_seconds"] is None
    assert provenance["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()

    data = load_trajectory(str(output))
    assert data.dimensions == 3
    assert set(data.species_by_agent.values()) == {"mosquito"}
    # Positions are converted from centimetres to metres.
    first = data.frames[0][0][0]
    assert first[0] == pytest.approx(0.0)
    assert first[2] == pytest.approx(1.0)
    # Velocities are derived from successive positions of the same agent.
    agent0_steps = sorted(step for step in data.steps if 0 in data.frames[step])
    velocities = [data.frames[step][0][1] for step in agent0_steps]
    assert velocities[0][0] == pytest.approx(1.0)
    assert velocities[1][0] == pytest.approx(1.0)
    # Last sample of each agent has no successor velocity.
    assert np.allclose(velocities[2], np.zeros(3))
    # Steps are assigned from the sorted unique datetimes.
    assert data.steps == [0, 1, 2]


def test_conversion_output_is_stable_when_source_rows_are_reordered(tmp_path):
    original = tmp_path / "original" / "input.csv"
    shuffled = tmp_path / "shuffled" / "input.csv"
    original.parent.mkdir()
    shuffled.parent.mkdir()
    write_source(original)
    source_lines = original.read_text(encoding="utf-8").splitlines()
    shuffled.write_text(
        "\n".join([source_lines[0], *reversed(source_lines[1:])]) + "\n",
        encoding="utf-8",
    )

    first_output = tmp_path / "first.csv"
    second_output = tmp_path / "second.csv"
    module.convert_source(original, first_output)
    module.convert_source(shuffled, second_output)

    assert first_output.read_bytes() == second_output.read_bytes()


def test_converter_refuses_to_overwrite_source_file(tmp_path):
    source = tmp_path / "source.csv"
    write_source(source)
    original_bytes = source.read_bytes()

    with pytest.raises(ValueError, match="input and output paths must be different"):
        module.convert_source(source, source)

    assert source.read_bytes() == original_bytes


def test_converter_refuses_metadata_path_that_aliases_source(tmp_path):
    source = tmp_path / "source.metadata.json"
    write_source(source)
    original_bytes = source.read_bytes()
    output = tmp_path / "source.csv"

    with pytest.raises(
        ValueError, match="metadata output path must be different from input"
    ):
        module.convert_source(source, output)

    assert source.read_bytes() == original_bytes
    assert not output.exists()


def test_converter_rejects_nonfinite_derived_velocity_before_writing(tmp_path):
    source = tmp_path / "overflow_velocity.csv"
    source.write_text(
        "id,datetime,x_cm,y_cm,z_cm\n"
        "a,2025-01-31 17:00:00.000000,-1e308,0,100\n"
        "a,2025-01-31 17:00:00.000001,1e308,0,100\n",
        encoding="utf-8",
    )
    output = tmp_path / "nested" / "converted.csv"

    with pytest.raises(ValueError, match="non-finite derived velocity"):
        module.convert_source(source, output)

    assert not output.exists()
    assert not output.parent.exists()


def test_converter_rejects_mixed_timezone_awareness_with_row_context(tmp_path):
    source = tmp_path / "mixed_timezone.csv"
    source.write_text(
        "id,datetime,x_cm,y_cm,z_cm\n"
        "a,2025-01-31 17:00:00.000000,0,0,100\n"
        "a,2025-01-31T17:00:00.010000+00:00,1,0,100\n",
        encoding="utf-8",
    )
    output = tmp_path / "converted.csv"

    with pytest.raises(ValueError, match="row 3 mixes timezone-aware"):
        module.convert_source(source, output)

    assert not output.exists()


def test_converter_marks_failed_csv_publication_and_keeps_existing_csv(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.csv"
    write_source(source)
    output = tmp_path / "converted.csv"
    output.write_text("previous output\n", encoding="utf-8")

    def fail_replace(_source, _destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        module.convert_source(source, output)

    assert output.read_text(encoding="utf-8") == "previous output\n"
    assert not output.with_suffix(".metadata.json").exists()
    assert (tmp_path / ".converted.csv.conversion-incomplete").is_file()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        ".converted.csv.conversion-incomplete",
        "converted.csv",
        "source.csv",
    ]


def test_converter_marks_metadata_publication_failure_and_blocks_rerun(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.csv"
    write_source(source)
    output = tmp_path / "converted.csv"
    metadata = output.with_suffix(".metadata.json")
    output.write_text("previous output\n", encoding="utf-8")
    metadata.write_text("previous metadata\n", encoding="utf-8")
    original_replace = module.os.replace

    def fail_metadata_replace(source_path, destination):
        if Path(destination) == metadata:
            raise OSError("simulated metadata publication failure")
        return original_replace(source_path, destination)

    monkeypatch.setattr(module.os, "replace", fail_metadata_replace)
    with pytest.raises(OSError, match="simulated metadata publication failure"):
        module.convert_source(source, output)

    marker = tmp_path / ".converted.csv.conversion-incomplete"
    assert marker.is_file()
    assert output.read_text(encoding="utf-8").startswith("step,time,agent_id")
    assert metadata.read_text(encoding="utf-8") == "previous metadata\n"
    monkeypatch.setattr(
        module,
        "parse_source",
        lambda *_args, **_kwargs: pytest.fail("source parsed before marker check"),
    )
    with pytest.raises(RuntimeError, match="incomplete mosquito conversion"):
        module.convert_source(source, output)


def test_converter_trims_source_header_whitespace(tmp_path):
    source = tmp_path / "spaced_header.csv"
    source.write_text(
        " id , datetime , x_cm , y_cm , z_cm \n"
        "a,2025-01-31 17:00:00.000000,0,0,100\n",
        encoding="utf-8",
    )
    output = tmp_path / "converted.csv"

    provenance = module.convert_source(source, output)

    assert provenance["rows_written"] == 1
    assert load_trajectory(output).species_by_agent == {0: "mosquito"}


def test_converter_accepts_utf8_bom_in_source_csv(tmp_path):
    source = tmp_path / "bom_source.csv"
    source.write_text(
        "id,datetime,x_cm,y_cm,z_cm\n"
        "a,2025-01-31 17:00:00.000000,0,0,100\n",
        encoding="utf-8-sig",
    )
    output = tmp_path / "converted.csv"

    provenance = module.convert_source(source, output)

    assert provenance["rows_written"] == 1
    assert load_trajectory(output).species_by_agent == {0: "mosquito"}


def test_converter_skips_blank_and_whitespace_only_source_rows(tmp_path):
    source = tmp_path / "blank_rows.csv"
    source.write_text(
        "id,datetime,x_cm,y_cm,z_cm\n"
        "a,2025-01-31 17:00:00.000000,0,0,100\n"
        "\n"
        "   \n"
        "a,2025-01-31 17:00:00.010000,1,0,100\n",
        encoding="utf-8",
    )
    output = tmp_path / "converted.csv"

    provenance = module.convert_source(source, output)

    assert provenance["rows_written"] == 2
    assert len(load_trajectory(output).steps) == 2


def test_converter_rejects_source_header_duplicates_after_trimming(tmp_path):
    source = tmp_path / "duplicate_header.csv"
    source.write_text(
        "id, id ,datetime,x_cm,y_cm,z_cm\n"
        "a,a,2025-01-31 17:00:00.000000,0,0,100\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="source header contains duplicate columns"):
        module.convert_source(source, tmp_path / "converted.csv")


def test_regular_dt_filter_keeps_only_uniform_agents(tmp_path):
    source = tmp_path / "mosquito_gap.csv"
    write_source_with_gap(source)
    output = tmp_path / "converted_regular.csv"
    provenance = module.convert_source(source, output, regular_dt=0.01)
    assert provenance["rows_written"] == 3
    assert provenance["agents_written"] == 1
    assert provenance["regular_dt_seconds"] == pytest.approx(0.01)
    data = load_trajectory(str(output))
    assert set(data.species_by_agent) == {0}


def test_regular_dt_tolerance_scales_down_for_submillisecond_intervals(tmp_path):
    source = tmp_path / "microsecond.csv"
    source.write_text(
        "id,datetime,x_cm,y_cm,z_cm\n"
        "a,2025-01-31T17:00:00.000000,0,0,100\n"
        "a,2025-01-31T17:00:00.000001,1,0,100\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="no agents have at least two consecutive"):
        module.convert_source(source, tmp_path / "converted.csv", regular_dt=1.5e-6)


@pytest.mark.parametrize(
    "regular_dt",
    [0.0, -0.01, float("nan"), float("inf"), True, "0.01"],
)
def test_regular_dt_requires_finite_positive_interval(tmp_path, regular_dt):
    source = tmp_path / "mosquito.csv"
    write_source(source)
    with pytest.raises(ValueError, match="finite positive"):
        module.convert_source(tmp_path / "mosquito.csv", tmp_path / "out.csv", regular_dt=regular_dt)


@pytest.mark.parametrize("species", ["", "   ", None])
def test_converter_requires_nonempty_species_label(tmp_path, species):
    source = tmp_path / "mosquito.csv"
    write_source(source)
    with pytest.raises(ValueError, match="species must be a non-empty string"):
        module.convert_source(source, tmp_path / "out.csv", species=species)


def test_regular_dt_no_match_fails_without_writing_empty_csv(tmp_path):
    source = tmp_path / "mosquito.csv"
    write_source(source)
    output = tmp_path / "empty.csv"
    with pytest.raises(ValueError, match="no agents"):
        module.convert_source(source, output, regular_dt=0.02)
    assert not output.exists()


@pytest.mark.parametrize(
    ("samples", "message"),
    [
        (
            [
                " ,2025-01-31 17:00:00.000000,0,0,100,1,0,0",
            ],
            "row 2 has an empty id",
        ),
        (
            [
                "a,2025-01-31 17:00:00.000000,0,0,100,1,0,0",
                "a,2025-01-31 17:00:00.000000,1,0,100,1,0,0",
            ],
            "row 3 duplicates id",
        ),
    ],
)
def test_converter_rejects_empty_or_duplicate_source_identity(tmp_path, samples, message):
    source = tmp_path / "bad_source.csv"
    header = "id,datetime,x_cm,y_cm,z_cm,speed_mps,acceleration_mps2,distance_cm\n"
    source.write_text(header + "\n".join(samples) + "\n", encoding="utf-8")
    output = tmp_path / "converted.csv"
    with pytest.raises(ValueError, match=message):
        module.convert_source(source, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            "a,not-a-date,0,0,100,1,0,0",
            "row 2 has invalid datetime",
        ),
        (
            "a,2025-01-31 17:00:00.000000,not-a-number,0,100,1,0,0",
            "row 2 has invalid x_cm",
        ),
        (
            "a,2025-01-31 17:00:00.000000,nan,0,100,1,0,0",
            "row 2 has non-finite x_cm",
        ),
    ],
)
def test_converter_reports_source_row_for_invalid_measurements(tmp_path, row, message):
    source = tmp_path / "bad_measurement.csv"
    header = "id,datetime,x_cm,y_cm,z_cm,speed_mps,acceleration_mps2,distance_cm\n"
    source.write_text(header + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        module.convert_source(source, tmp_path / "out.csv")


@pytest.mark.parametrize(
    ("header", "row", "message"),
    [
        (
            "id,datetime,x_cm,y_cm,z_cm,x_cm",
            "a,2025-01-31 17:00:00.000000,0,0,100,0",
            "source header contains duplicate columns",
        ),
        (
            "id,datetime,x_cm,,z_cm",
            "a,2025-01-31 17:00:00.000000,0,0,100",
            "source header contains an empty column name",
        ),
        (
            "id,datetime,x_cm,y_cm,z_cm",
            "a,2025-01-31 17:00:00.000000,0,0",
            "row 2 has a different number of values",
        ),
        (
            "id,datetime,x_cm,y_cm,z_cm",
            "a,2025-01-31 17:00:00.000000,0,0,100,extra",
            "row 2 has a different number of values",
        ),
    ],
)
def test_converter_rejects_malformed_source_csv_structure(
    tmp_path, header, row, message
):
    source = tmp_path / "malformed_source.csv"
    source.write_text(header + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        module.convert_source(source, tmp_path / "out.csv")
