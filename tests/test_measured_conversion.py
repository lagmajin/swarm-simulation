import importlib.util
import hashlib
from pathlib import Path

import pytest

from swarm_sim.calibration import estimate_species_stats, load_trajectory

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "convert_vanbreugel_trajectories.py"
spec = importlib.util.spec_from_file_location("convert_vanbreugel", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def write_source(path, start_frame):
    rows = ["x,y,z,xvel,yvel,zvel,time,frame"]
    for index in range(5):
        rows.append(
            f"{index * 0.01},{index * 0.001},0.2,1.0,0.1,0.0,{index * 0.01:.2f},{start_frame + index}"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_conversion_produces_loadable_nonoverlapping_trajectories(tmp_path):
    first = tmp_path / "a.csv"
    second = tmp_path / "b.csv"
    write_source(first, 100)
    write_source(second, 500)
    output = tmp_path / "nested" / "converted.csv"
    provenance = module.convert_files([first, second], output)
    assert provenance["rows_written"] == 10
    assert not output.with_name(f".{output.name}.conversion-incomplete").exists()
    assert provenance["files"][0]["sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert provenance["files"][1]["sha256"] == hashlib.sha256(second.read_bytes()).hexdigest()

    data = load_trajectory(str(output))
    assert data.dimensions == 3
    assert set(data.species_by_agent.values()) == {"fly"}
    # Non-overlapping global steps per agent.
    agent_steps = {
        agent_id: [step for step in data.steps if agent_id in data.frames[step]]
        for agent_id in data.species_by_agent
    }
    assert max(agent_steps[0]) < min(agent_steps[1])
    stats = estimate_species_stats(data)
    assert stats["fly"]["speed_mean"] > 0.9


def test_conversion_keeps_existing_output_when_provenance_hashing_fails(
    tmp_path, monkeypatch
):
    source = tmp_path / "source.csv"
    write_source(source, 10)
    output = tmp_path / "converted.csv"
    output.write_text("previous complete output\n", encoding="utf-8")

    def fail_hash(_path):
        raise OSError("source became unavailable")

    monkeypatch.setattr(module, "sha256_file", fail_hash)

    with pytest.raises(OSError, match="source became unavailable"):
        module.convert_files([source], output)

    assert output.read_text(encoding="utf-8") == "previous complete output\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "converted.csv",
        "source.csv",
    ]


def test_conversion_keeps_times_increasing_when_snippet_sampling_rates_differ(
    tmp_path,
):
    slow = tmp_path / "slow.csv"
    fast = tmp_path / "fast.csv"
    slow_rows = ["x,y,z,xvel,yvel,zvel,time,frame"]
    for frame in range(12):
        slow_rows.append(
            f"0,0,0,1,0,0,{frame * 100:.1f},{frame}"
        )
    slow.write_text("\n".join(slow_rows) + "\n", encoding="utf-8")
    fast.write_text(
        "x,y,z,xvel,yvel,zvel,time,frame\n"
        "0,0,0,1,0,0,0,0\n"
        "0.01,0,0,1,0,0,0.01,1\n",
        encoding="utf-8",
    )
    output = tmp_path / "mixed_dt.csv"

    module.convert_files([slow, fast], output)
    data = load_trajectory(output)

    assert all(
        data.times[step] > data.times[previous]
        for previous, step in zip(data.steps, data.steps[1:])
    )


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("nan,0.0,0.2,1.0,0.1,0.0,0.0,10", "row 2 has non-finite x"),
        ("0.0,0.0,0.2,1.0,0.1,0.0,inf,10", "row 2 has non-finite time"),
        ("0.0,0.0,0.2,1.0,0.1,0.0,0.0,10.5", "row 2 has non-integer frame"),
        ("0.0,0.0,0.2,1.0,0.1,0.0,0.0,-1", "row 2 has negative frame"),
        ("0.0,0.0,0.2,1.0,0.1,0.0,0.0,nope", "row 2 has invalid frame"),
    ],
)
def test_source_parser_rejects_non_finite_values_and_fractional_frames(
    tmp_path, row, message
):
    source = tmp_path / "invalid.csv"
    source.write_text(
        "x,y,z,xvel,yvel,zvel,time,frame\n" + row + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        module.read_source(source)


def test_source_parser_rejects_duplicate_frames_with_row_context(tmp_path):
    source = tmp_path / "duplicate_frame.csv"
    source.write_text(
        "x,y,z,xvel,yvel,zvel,time,frame\n"
        "0.0,0.0,0.2,1.0,0.1,0.0,0.0,10\n"
        "0.1,0.0,0.2,1.0,0.1,0.0,0.01,10\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="row 3 duplicates frame 10"):
        module.read_source(source)


def test_source_parser_skips_empty_rows_without_weakening_field_validation(tmp_path):
    source = tmp_path / "blank_rows.csv"
    source.write_text(
        "x,y,z,xvel,yvel,zvel,time,frame\n"
        "0.0,0.0,0.2,1.0,0.1,0.0,0.0,10\n"
        "\n"
        "0.1,0.0,0.2,1.0,0.1,0.0,0.01,11\n"
        "   ,   ,   ,   ,   ,   ,   ,   \n",
        encoding="utf-8",
    )

    records = module.read_source(source)

    assert [record["frame"] for record in records] == [10, 11]


@pytest.mark.parametrize(
    ("second_row", "message"),
    [
        ("0.1,0.0,0.2,1.0,0.1,0.0,0.01,9", "row 3 has frame 9 out of order"),
        (
            "0.1,0.0,0.2,1.0,0.1,0.0,0.0,11",
            "row 3 has time 0.0 that does not increase",
        ),
        (
            "0.1,0.0,0.2,1.0,0.1,0.0,-0.01,11",
            "row 3 has time -0.01 that does not increase",
        ),
    ],
)
def test_source_parser_rejects_out_of_order_frame_or_time(
    tmp_path, second_row, message
):
    source = tmp_path / "out_of_order.csv"
    source.write_text(
        "x,y,z,xvel,yvel,zvel,time,frame\n"
        "0.0,0.0,0.2,1.0,0.1,0.0,0.0,10\n"
        + second_row
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        module.read_source(source)


def test_source_parser_accepts_utf8_bom(tmp_path):
    source = tmp_path / "bom_source.csv"
    source.write_text(
        "x,y,z,xvel,yvel,zvel,time,frame\n"
        "0.0,0.0,0.2,1.0,0.1,0.0,0.0,10\n",
        encoding="utf-8-sig",
    )

    records = module.read_source(source)

    assert len(records) == 1
    assert records[0]["frame"] == 10


def test_conversion_preserves_adjacent_frame_ids_above_float_integer_precision(
    tmp_path,
):
    source = tmp_path / "large_frame_ids.csv"
    source.write_text(
        "x,y,z,xvel,yvel,zvel,time,frame\n"
        "0,0,0,1,0,0,0,9007199254740993\n"
        "0.01,0,0,1,0,0,0.01,9007199254740994\n",
        encoding="utf-8",
    )
    output = tmp_path / "large_frame_output.csv"

    module.convert_files([source], output)

    data = load_trajectory(output)
    assert data.steps == [0, 1]


def test_source_parser_rejects_finite_times_with_overflowing_interval(tmp_path):
    source = tmp_path / "overflowing_time_interval.csv"
    source.write_text(
        "x,y,z,xvel,yvel,zvel,time,frame\n"
        "0,0,0,1,0,0,-1.7e308,0\n"
        "1,0,0,1,0,0,1.7e308,1\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="time interval after .* must be finite"):
        module.read_source(source)


def test_source_parser_normalizes_header_whitespace(tmp_path):
    source = tmp_path / "spaced_header.csv"
    source.write_text(
        " x , y,z,xvel,yvel,zvel,time,frame \n"
        "0.0,0.0,0.2,1.0,0.1,0.0,0.0,10\n",
        encoding="utf-8",
    )

    records = module.read_source(source)

    assert len(records) == 1
    assert records[0]["frame"] == 10


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ("x,y,z,xvel,yvel,zvel,time,frame,", "empty column name"),
        ("x, x ,y,z,xvel,yvel,zvel,time,frame", "duplicate columns"),
    ],
)
def test_source_parser_rejects_empty_or_normalized_duplicate_headers(
    tmp_path, header, message
):
    source = tmp_path / "bad_header.csv"
    source.write_text(header + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        module.read_source(source)


def test_source_parser_rejects_duplicate_header_columns(tmp_path):
    source = tmp_path / "duplicate_header.csv"
    source.write_text(
        "x,y,z,xvel,yvel,zvel,time,frame,x\n"
        "0.0,0.0,0.2,1.0,0.1,0.0,0.0,10,0.3\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match=r"duplicate columns \['x'\]"
    ):
        module.read_source(source)


@pytest.mark.parametrize(
    "row",
    [
        "0.0,0.0,0.2,1.0,0.1,0.0,0.0,10,unexpected",
        "0.0,0.0,0.2,1.0,0.1,0.0,0.0",
    ],
)
def test_source_parser_rejects_rows_with_wrong_field_count(tmp_path, row):
    source = tmp_path / "wrong_field_count.csv"
    source.write_text(
        "x,y,z,xvel,yvel,zvel,time,frame\n" + row + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError, match="row 2 has a different number of fields"
    ):
        module.read_source(source)


def test_conversion_rejects_output_equal_to_source_without_truncating_it(tmp_path):
    source = tmp_path / "source.csv"
    write_source(source, 10)
    original = source.read_bytes()

    with pytest.raises(ValueError, match="output path must be different"):
        module.convert_files([source], source)

    assert source.read_bytes() == original


def test_conversion_rejects_metadata_path_equal_to_source_without_overwriting_it(
    tmp_path,
):
    source = tmp_path / "result.metadata.json"
    write_source(source, 10)
    original = source.read_bytes()
    output = tmp_path / "result.csv"

    with pytest.raises(ValueError, match="metadata output path must be different"):
        module.convert_files([source], output)

    assert source.read_bytes() == original
    assert not output.exists()


def test_conversion_validates_all_sources_before_truncating_existing_output(tmp_path):
    valid = tmp_path / "valid.csv"
    write_source(valid, 10)
    invalid = tmp_path / "invalid.csv"
    invalid.write_text(
        "x,y,z,xvel,yvel,zvel,time,frame\n"
        "0.0,0.0,0.2,1.0,0.1,0.0,nan,10\n",
        encoding="utf-8",
    )
    output = tmp_path / "converted.csv"
    output.write_text("previous complete conversion\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid.csv: row 2 has non-finite time"):
        module.convert_files([valid, invalid], output)

    assert output.read_text(encoding="utf-8") == "previous complete conversion\n"


@pytest.mark.parametrize("source_count", [0, 1])
def test_conversion_rejects_empty_source_set_without_creating_output(
    tmp_path, source_count
):
    sources = []
    if source_count:
        empty = tmp_path / "empty.csv"
        empty.write_text(
            "x,y,z,xvel,yvel,zvel,time,frame\n",
            encoding="utf-8",
        )
        sources.append(empty)
    output = tmp_path / "converted.csv"

    with pytest.raises(ValueError, match="at least one source trajectory row"):
        module.convert_files(sources, output)

    assert not output.exists()


@pytest.mark.parametrize("species", ["", "   ", None, 3])
def test_conversion_rejects_empty_or_non_string_species_before_output(
    tmp_path, species
):
    source = tmp_path / "source.csv"
    write_source(source, 10)
    output = tmp_path / "converted.csv"

    with pytest.raises(ValueError, match="species must be a non-empty string"):
        module.convert_files([source], output, species=species)

    assert not output.exists()


def test_conversion_trims_species_name(tmp_path):
    source = tmp_path / "source.csv"
    write_source(source, 10)
    output = tmp_path / "converted.csv"

    provenance = module.convert_files([source], output, species="  fly  ")

    assert provenance["species"] == "fly"
    assert load_trajectory(output).species_by_agent == {0: "fly"}


@pytest.mark.parametrize("failed_name", ["converted.csv", "converted.metadata.json"])
def test_conversion_publication_failure_marks_outputs_incomplete(
    tmp_path, monkeypatch, failed_name
):
    source = tmp_path / "source.csv"
    write_source(source, 10)
    output = tmp_path / "converted.csv"
    marker = output.with_name(f".{output.name}.conversion-incomplete")
    original_replace = module.os.replace

    def fail_selected_replace(source_path, destination):
        if Path(destination).name == failed_name:
            raise OSError("simulated conversion publication failure")
        return original_replace(source_path, destination)

    monkeypatch.setattr(module.os, "replace", fail_selected_replace)
    with pytest.raises(OSError, match="simulated conversion publication failure"):
        module.convert_files([source], output)

    assert marker.is_file()
    assert "Inspect or restore" in marker.read_text(encoding="utf-8")
    assert not any(path.name.endswith(".tmp") for path in tmp_path.iterdir())

    monkeypatch.setattr(
        module,
        "read_source",
        lambda *_args: pytest.fail("marked output must block conversion first"),
    )
    with pytest.raises(RuntimeError, match="incomplete trajectory conversion"):
        module.convert_files([source], output)
