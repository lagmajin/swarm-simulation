#!/usr/bin/env python
"""Render a 3D point-flight trajectory as an animated insect swarm in Blender.

Run from Blender's bundled Python environment, for example:

    blender --background --python scripts/blender_render_flight.py -- \
        --trajectory results/flight/flying_3d/seed0/trajectory.csv \
        --output-dir results/cg-video --agents 40 --start-step 0 --end-step 59

The trajectory remains the scientific input.  Body orientation comes from
velocity; wing flapping and size variation are deterministic presentation
choices (see ``swarm_sim.cg_animation``), not simulated aerodynamics.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from collections import Counter
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swarm_sim.cg_animation import individual_scale, wing_flap_angle  # noqa: E402
from swarm_sim.species import PROFILES, SpeciesProfile, assign_species  # noqa: E402

SCALE = 0.12
CENTER = Vector((25.0, 25.0, 12.0))
VALID_ROLES = frozenset({"none", "follower", "leader", "removed_leader"})


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--agents", type=int, default=40)
    parser.add_argument("--start-step", type=int, default=0)
    parser.add_argument("--end-step", type=int, default=59)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--flap-hz", type=float, default=None, help="override species flap frequencies when set")
    parser.add_argument("--species-mode", choices=("mixed", "fly", "mosquito"), default="mixed")
    parser.add_argument("--predator-trajectory", type=Path, default=None, help="optional predator.csv from run_flight_experiment.py")
    parser.add_argument("--mosquito-fraction", type=float, default=0.35)
    parser.add_argument("--camera-scale", type=float, default=1.0, help="multiply the default camera distance (smaller = closer)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stills", type=str, default=None, help="comma-separated steps to render as stills instead of an animation")
    parser.add_argument("--format", choices=("pngs", "mp4"), default="pngs")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.agents <= 0:
        raise SystemExit("--agents must be positive")
    if args.start_step < 0:
        raise SystemExit("--start-step must be non-negative")
    if args.end_step < args.start_step:
        raise SystemExit("--end-step must be greater than or equal to --start-step")
    if args.width <= 0 or args.height <= 0:
        raise SystemExit("--width and --height must be positive")
    if args.seed < 0:
        raise SystemExit("--seed must be non-negative")
    if not math.isfinite(args.camera_scale) or args.camera_scale <= 0:
        raise SystemExit("--camera-scale must be finite and positive")
    if args.flap_hz is not None and (
        not math.isfinite(args.flap_hz) or args.flap_hz < 0
    ):
        raise SystemExit("--flap-hz must be finite and non-negative")
    if not math.isfinite(args.mosquito_fraction) or not (
        0.0 <= args.mosquito_fraction <= 1.0
    ):
        raise SystemExit("--mosquito-fraction must be finite and in [0, 1]")


def parse_still_steps(value: str | None) -> list[int] | None:
    if value is None:
        return None
    entries = [entry.strip() for entry in value.split(",")]
    if any(not entry or re.fullmatch(r"[0-9]+", entry) is None for entry in entries):
        raise SystemExit("--stills must be a comma-separated list of non-negative steps")
    try:
        steps = [int(entry) for entry in entries]
    except ValueError as error:
        raise SystemExit(
            "--stills must be a comma-separated list of non-negative steps"
        ) from error
    if len(set(steps)) != len(steps):
        raise SystemExit("--stills must not contain duplicates")
    return steps


def _finite_float(row: dict, field: str, row_number: int, source: str) -> float:
    raw_value = row.get(field)
    try:
        value = float(raw_value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(
            f"{source} row {row_number} has invalid numeric {field} {raw_value!r}"
        ) from error
    if not math.isfinite(value):
        raise ValueError(
            f"{source} row {row_number} has non-finite numeric {field} {raw_value!r}"
        )
    return value


def _integer(row: dict, field: str, row_number: int, source: str) -> int:
    raw_value = row.get(field)
    try:
        return int(raw_value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(
            f"{source} row {row_number} has invalid integer {field} {raw_value!r}"
        ) from error


def _validate_csv_row(row: dict, row_number: int, source: str) -> None:
    if None in row or any(value is None for value in row.values()):
        raise ValueError(
            f"{source} row {row_number} has a different number of values than the header"
        )


def _iter_csv_rows(reader: csv.DictReader, path: Path, source: str):
    try:
        for row in reader:
            if None not in row and all(value is None for value in row.values()):
                continue
            yield row
    except UnicodeDecodeError as error:
        raise ValueError(f"{source} trajectory {path} is not valid UTF-8") from error
    except OSError as error:
        raise ValueError(f"cannot read {source} trajectory {path}: {error}") from error


def _read_csv_header(reader: csv.DictReader, path: Path, source: str) -> list[str]:
    try:
        return _validate_csv_header(reader.fieldnames, source)
    except UnicodeDecodeError as error:
        raise ValueError(f"{source} trajectory {path} is not valid UTF-8") from error
    except OSError as error:
        raise ValueError(f"cannot read {source} trajectory {path}: {error}") from error


def _open_trajectory(path: Path, source: str):
    try:
        return path.open(newline="", encoding="utf-8-sig")
    except OSError as error:
        raise ValueError(f"cannot read {source} trajectory {path}: {error}") from error


def _validate_csv_header(fieldnames: list[str] | None, source: str) -> list[str]:
    if fieldnames is None:
        raise ValueError(f"{source} trajectory is missing a header")
    normalized = [name.strip() if name is not None else "" for name in fieldnames]
    if any(not name for name in normalized):
        raise ValueError(f"{source} trajectory header contains an empty column name")
    duplicates = sorted(
        name for name, count in Counter(normalized).items() if count > 1
    )
    if duplicates:
        raise ValueError(
            f"{source} trajectory header contains duplicate columns: {duplicates}"
        )
    return normalized


def _validate_increasing_times(
    frame_times: dict[int, float], source: str
) -> None:
    ordered_steps = sorted(frame_times)
    for previous_step, step in zip(ordered_steps, ordered_steps[1:]):
        previous_time = frame_times[previous_step]
        time = frame_times[step]
        if time <= previous_time:
            raise ValueError(
                f"{source} trajectory times must increase with step: "
                f"step {previous_step} has {previous_time}, "
                f"step {step} has {time}"
            )


def validate_still_steps(still_steps: list[int] | None, selected_steps: list[int]) -> None:
    if still_steps is None:
        return
    selected = set(selected_steps)
    missing = [step for step in still_steps if step not in selected]
    if missing:
        raise SystemExit(
            f"--stills contains steps outside the selected trajectory range: {missing}"
        )


def validate_agent_frame_coverage(
    steps: list[int], frames: dict[int, list[dict]], agent_limit: int
) -> None:
    if not steps:
        return
    agent_ids = sorted({row["id"] for step in steps for row in frames[step]})[
        :agent_limit
    ]
    for step in steps:
        present = {row["id"] for row in frames[step]}
        missing = [agent_id for agent_id in agent_ids if agent_id not in present]
        if missing:
            preview = ", ".join(str(agent_id) for agent_id in missing[:5])
            if len(missing) > 5:
                preview += ", ..."
            raise ValueError(
                f"trajectory step {step} is missing {len(missing)} selected "
                f"agent(s): {preview}"
            )


def selected_frame_range(steps: list[int]) -> tuple[int, int]:
    if not steps:
        raise ValueError("selected trajectory steps must not be empty")
    return min(steps), max(steps)


def prepare_output_dir(path: Path) -> Path:
    output_dir = path.resolve()
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise SystemExit(f"cannot prepare output directory {output_dir}: {error}") from error
    if not output_dir.is_dir():
        raise SystemExit(f"output path is not a directory: {output_dir}")
    return output_dir


def load_trajectory(path: Path) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    frame_times: dict[int, float] = {}
    frame_agent_ids: dict[int, set[int]] = defaultdict(set)
    species_by_agent: dict[int, str] = {}
    roles_by_agent: dict[int, dict[int, tuple[str, int]]] = defaultdict(dict)
    with _open_trajectory(path, "swarm") as handle:
        reader = csv.DictReader(handle)
        reader.fieldnames = _read_csv_header(reader, path, "trajectory")
        required = {"step", "time", "agent_id", "x", "y", "z", "v_x", "v_y", "v_z"}
        if not required.issubset(reader.fieldnames):
            raise ValueError(f"trajectory must contain columns: {sorted(required)}")
        for row_number, row in enumerate(
            _iter_csv_rows(reader, path, "trajectory"), start=2
        ):
            _validate_csv_row(row, row_number, "trajectory")
            step = _integer(row, "step", row_number, "trajectory")
            agent_id = _integer(row, "agent_id", row_number, "trajectory")
            if step < 0:
                raise ValueError(f"trajectory row {row_number} has negative step {step}")
            if agent_id < 0:
                raise ValueError(
                    f"trajectory row {row_number} has negative agent_id {agent_id}"
                )
            if agent_id in frame_agent_ids[step]:
                raise ValueError(
                    f"trajectory step {step} duplicates agent_id {agent_id}"
                )
            frame_agent_ids[step].add(agent_id)
            time = _finite_float(row, "time", row_number, "trajectory")
            if step in frame_times and not math.isclose(
                frame_times[step], time, rel_tol=0.0, abs_tol=1e-9
            ):
                raise ValueError(
                    f"trajectory step {step} has inconsistent times: "
                    f"{frame_times[step]} and {time}"
                )
            frame_times[step] = time
            species = (row.get("species") or "").strip() or None
            if species is not None and species not in PROFILES:
                raise ValueError(
                    f"trajectory row {row_number} has unknown species {species!r}; "
                    f"expected one of {sorted(PROFILES)}"
                )
            if (
                species is not None
                and agent_id in species_by_agent
                and species_by_agent[agent_id] != species
            ):
                raise ValueError(
                    f"trajectory row {row_number} changes species for agent "
                    f"{agent_id}: {species_by_agent[agent_id]!r} to {species!r}"
                )
            if species is not None:
                species_by_agent.setdefault(agent_id, species)
            role = (row.get("role") or "").strip() or None
            if role is not None and role not in VALID_ROLES:
                raise ValueError(
                    f"trajectory row {row_number} has unknown role {role!r}; "
                    f"expected one of {sorted(VALID_ROLES)}"
                )
            if role is not None:
                roles_by_agent[agent_id][step] = (role, row_number)
            grouped[step].append(
                {
                    "time": time,
                    "id": agent_id,
                    "species": species,
                    "role": role,
                    "pos": Vector(
                        tuple(
                            _finite_float(row, field, row_number, "trajectory")
                            for field in ("x", "y", "z")
                        )
                    ),
                    "vel": Vector(
                        tuple(
                            _finite_float(row, field, row_number, "trajectory")
                            for field in ("v_x", "v_y", "v_z")
                        )
                    ),
                }
            )
    for agent_id, role_samples in roles_by_agent.items():
        ordered_roles = sorted(role_samples.items())
        previous_role: str | None = None
        for _step, (role, row_number) in ordered_roles:
            if (
                previous_role is not None
                and role != previous_role
                and not (previous_role == "leader" and role == "removed_leader")
            ):
                raise ValueError(
                    f"trajectory row {row_number} has invalid role transition for "
                    f"agent {agent_id}: {previous_role!r} to {role!r}"
                )
            previous_role = role
    _validate_increasing_times(frame_times, "swarm")
    return dict(grouped)


def load_predator_trajectory(path: Path) -> dict[int, dict]:
    """Load predator.csv written by run_flight_experiment.py."""
    frames: dict[int, dict] = {}
    with _open_trajectory(path, "predator") as handle:
        reader = csv.DictReader(handle)
        reader.fieldnames = _read_csv_header(reader, path, "predator")
        required = {"step", "time", "x", "y", "v_x", "v_y"}
        if not required.issubset(reader.fieldnames):
            raise ValueError(f"predator trajectory must contain columns: {sorted(required)}")
        has_z = "z" in reader.fieldnames
        has_v_z = "v_z" in reader.fieldnames
        if has_z != has_v_z:
            raise ValueError(
                "predator trajectory must contain both 'z' and 'v_z' columns, or neither"
            )
        for row_number, row in enumerate(
            _iter_csv_rows(reader, path, "predator trajectory"), start=2
        ):
            _validate_csv_row(row, row_number, "predator trajectory")
            step = _integer(row, "step", row_number, "predator trajectory")
            if step < 0:
                raise ValueError(
                    f"predator trajectory row {row_number} has negative step {step}"
                )
            if step in frames:
                raise ValueError(f"predator trajectory duplicates step {step}")
            position = Vector(
                (
                    _finite_float(row, "x", row_number, "predator trajectory"),
                    _finite_float(row, "y", row_number, "predator trajectory"),
                    (
                        _finite_float(row, "z", row_number, "predator trajectory")
                        if "z" in row
                        else 0.0
                    ),
                )
            )
            velocity = Vector(
                (
                    _finite_float(row, "v_x", row_number, "predator trajectory"),
                    _finite_float(row, "v_y", row_number, "predator trajectory"),
                    (
                        _finite_float(row, "v_z", row_number, "predator trajectory")
                        if "v_z" in row
                        else 0.0
                    ),
                )
            )
            frames[step] = {
                "time": _finite_float(row, "time", row_number, "predator trajectory"),
                "pos": position,
                "vel": velocity,
            }
    _validate_increasing_times(
        {step: frame["time"] for step, frame in frames.items()}, "predator"
    )
    return frames


def validate_predator_frames(
    steps: list[int],
    predator_frames: dict[int, dict],
    swarm_frames: dict[int, list[dict]] | None = None,
) -> None:
    """Reject predator tracks that omit a selected swarm frame."""
    missing = [step for step in steps if step not in predator_frames]
    if missing:
        preview = ", ".join(str(step) for step in missing[:5])
        if len(missing) > 5:
            preview += ", ..."
        raise ValueError(
            f"predator trajectory is missing {len(missing)} selected step(s): {preview}"
        )
    if swarm_frames is not None:
        for step in steps:
            swarm_time = swarm_frames[step][0]["time"]
            predator_time = predator_frames[step]["time"]
            if not math.isclose(swarm_time, predator_time, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(
                    f"predator trajectory step {step} has time {predator_time}; "
                    f"swarm trajectory time is {swarm_time}"
                )


def load_selected_predator_frames(
    path: Path | None,
    steps: list[int],
    swarm_frames: dict[int, list[dict]],
) -> dict[int, dict] | None:
    if path is None:
        return None
    predator_frames = load_predator_trajectory(path)
    validate_predator_frames(steps, predator_frames, swarm_frames)
    return predator_frames


def ellipsoid_mesh(name: str, radii: tuple[float, float, float], segments: int = 14, rings: int = 9) -> bpy.types.Mesh:
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    rx, ry, rz = radii
    for ring_index in range(rings + 1):
        phi = math.pi * ring_index / rings
        for segment_index in range(segments):
            theta = 2.0 * math.pi * segment_index / segments
            vertices.append(
                (
                    rx * math.cos(phi),
                    ry * math.sin(phi) * math.cos(theta),
                    rz * math.sin(phi) * math.sin(theta),
                )
            )
    for ring_index in range(rings):
        for segment_index in range(segments):
            a = ring_index * segments + segment_index
            b = ring_index * segments + (segment_index + 1) % segments
            c = (ring_index + 1) * segments + (segment_index + 1) % segments
            d = (ring_index + 1) * segments + segment_index
            faces.append((a, b, c, d))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    return mesh


def tapered_mesh(name: str, length: float, max_radius: float) -> bpy.types.Mesh:
    """Lathe a tapered abdomen/profile along +X (point toward -X)."""
    segments = 12
    profile = [(0.0, 0.02), (0.25, 0.55), (0.55, 1.0), (0.85, 0.72), (1.0, 0.18)]
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for fraction, radius_scale in profile:
        x = -length * fraction
        radius = max_radius * radius_scale
        for segment_index in range(segments):
            theta = 2.0 * math.pi * segment_index / segments
            vertices.append((x, radius * math.cos(theta), radius * math.sin(theta)))
    for profile_index in range(len(profile) - 1):
        for segment_index in range(segments):
            a = profile_index * segments + segment_index
            b = profile_index * segments + (segment_index + 1) % segments
            c = (profile_index + 1) * segments + (segment_index + 1) % segments
            d = (profile_index + 1) * segments + segment_index
            faces.append((a, b, c, d))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    return mesh


def wing_mesh(name: str, side: int, span: float = 0.88, chord: float = 1.0) -> bpy.types.Mesh:
    sign = 1.0 if side > 0 else -1.0
    y_scale = span / 0.88
    base_points = [
        (0.14, 0.0, 0.0),
        (-0.02, 0.28, 0.01),
        (-0.30, 0.70, 0.02),
        (-0.08, 0.88, 0.02),
        (0.08, 0.62, 0.01),
    ]
    vertices = [(x * chord, sign * y * y_scale, z) for x, y, z in base_points]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], [(0, 1, 2, 3, 4)])
    mesh.update()
    return mesh


def wing_vein_mesh(name: str, side: int, span: float = 0.88, chord: float = 1.0) -> bpy.types.Mesh:
    """Thin raised strips on the wing membrane: one main vein and two branches."""
    sign = 1.0 if side > 0 else -1.0
    y_scale = span / 0.88
    root = Vector((0.10 * chord, 0.0))
    targets = [
        Vector((-0.08 * chord, sign * 0.84 * y_scale)),
        Vector((-0.28 * chord, sign * 0.68 * y_scale)),
        Vector((0.06 * chord, sign * 0.58 * y_scale)),
    ]
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for vein_index, target in enumerate(targets):
        direction = target - root
        direction.normalize()
        perpendicular = Vector((-direction.y, direction.x))
        half_width = 0.022 if vein_index == 0 else 0.014
        base = len(vertices)
        for point, width_scale in ((root, 1.0), (target, 0.55)):
            vertices.append((point.x - perpendicular.x * half_width * width_scale, point.y - perpendicular.y * half_width * width_scale, 0.03))
            vertices.append((point.x + perpendicular.x * half_width * width_scale, point.y + perpendicular.y * half_width * width_scale, 0.03))
        faces.append((base, base + 1, base + 3, base + 2))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    return mesh


def make_material(name: str, color: tuple[float, ...], roughness: float = 0.55, alpha: float = 1.0) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    principled = material.node_tree.nodes["Principled BSDF"]
    principled.inputs["Base Color"].default_value = (*color, 1.0)
    principled.inputs["Roughness"].default_value = roughness
    principled.inputs["Alpha"].default_value = alpha
    if alpha < 1.0:
        for method in ("BLENDED", "DITHERED"):
            try:
                material.surface_render_method = method
                break
            except Exception:
                continue
    return material


def make_banded_material(
    name: str,
    base_color: tuple[float, float, float],
    band_color: tuple[float, float, float],
    band_scale: float,
    direction: str,
    roughness: float = 0.55,
) -> bpy.types.Material:
    """Procedural banded/striped material driven by object coordinates.

    A sine wave texture (bands along one object axis) is mapped through a
    colour ramp between the band and base colours, with a subtle bump.
    This is a stylised surface pattern, not a measured texture.
    """
    material = make_material(name, base_color, roughness=roughness)
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    principled = nodes["Principled BSDF"]
    texcoord = nodes.new("ShaderNodeTexCoord")
    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = direction
    wave.wave_profile = "SIN"
    wave.inputs["Scale"].default_value = band_scale
    if "Distortion" in wave.inputs:
        wave.inputs["Distortion"].default_value = 0.0
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.3
    ramp.color_ramp.elements[0].color = (*band_color, 1.0)
    ramp.color_ramp.elements[1].position = 0.7
    ramp.color_ramp.elements[1].color = (*base_color, 1.0)
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.01
    links.new(texcoord.outputs["Object"], wave.inputs["Vector"])
    links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], principled.inputs["Base Color"])
    links.new(wave.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], principled.inputs["Normal"])
    return material


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for collection in (bpy.data.meshes, bpy.data.cameras, bpy.data.lights):
        for item in list(collection):
            if item.users == 0:
                collection.remove(item)


def make_species_assets(profile: SpeciesProfile) -> tuple[dict[str, bpy.types.Mesh], dict[str, bpy.types.Material]]:
    """Build shared meshes/materials for one species archetype."""
    prefix = profile.name
    meshes = {
        "thorax": ellipsoid_mesh(f"{prefix}_Thorax", profile.thorax_radii),
        "abdomen": tapered_mesh(f"{prefix}_Abdomen", profile.abdomen_length, profile.abdomen_radius),
        "head": ellipsoid_mesh(f"{prefix}_Head", profile.head_radii),
        "eye": ellipsoid_mesh(f"{prefix}_Eye", profile.eye_radii, segments=10, rings=7),
        "wing_L": wing_mesh(f"{prefix}_WingL", 1, profile.wing_span, profile.wing_chord),
        "wing_R": wing_mesh(f"{prefix}_WingR", -1, profile.wing_span, profile.wing_chord),
        "vein_L": wing_vein_mesh(f"{prefix}_WingVeinsL", 1, profile.wing_span, profile.wing_chord),
        "vein_R": wing_vein_mesh(f"{prefix}_WingVeinsR", -1, profile.wing_span, profile.wing_chord),
        "leg": ellipsoid_mesh(f"{prefix}_Leg", (0.17, 0.015, 0.015), segments=8, rings=5),
    }
    dark = tuple(component * 0.7 for component in profile.body_color)
    materials = {
        "body": make_banded_material(
            f"{prefix}_Body",
            profile.body_color,
            profile.thorax_stripe_color,
            profile.thorax_stripe_scale,
            "Y",
            roughness=0.5,
        ),
        "abdomen": make_banded_material(
            f"{prefix}_Abdomen",
            profile.abdomen_color,
            profile.abdomen_band_color,
            profile.abdomen_band_scale,
            "X",
            roughness=0.55,
        ),
        "eye": make_material(f"{prefix}_Eyes", profile.eye_color, roughness=0.18),
        "leg": make_material(f"{prefix}_Legs", dark, roughness=0.6),
        "vein": make_material(f"{prefix}_WingVeins", (0.13, 0.14, 0.15), roughness=0.6),
    }
    wing_material = make_material(
        f"{prefix}_Wings", profile.wing_color, roughness=0.35, alpha=profile.wing_alpha
    )
    meshes["wing_L"].materials.append(wing_material)
    meshes["wing_R"].materials.append(wing_material)
    meshes["vein_L"].materials.append(materials["vein"])
    meshes["vein_R"].materials.append(materials["vein"])
    meshes["leg"].materials.append(materials["leg"])
    return meshes, materials


def build_insect(
    agent_id: int,
    meshes: dict[str, bpy.types.Mesh],
    materials: dict[str, bpy.types.Material],
    collection: bpy.context.collection,
    profile: SpeciesProfile,
) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    parent = bpy.data.objects.new(f"agent_{agent_id}", None)
    collection.objects.link(parent)
    parent.empty_display_size = 0.1
    parent.rotation_mode = "QUATERNION"
    parent.scale = (individual_scale(agent_id) * profile.body_scale,) * 3

    eye_x, eye_y, eye_z = profile.eye_offset
    parts = [
        ("thorax", meshes["thorax"], materials["body"], (-0.02, 0.0, 0.0)),
        ("abdomen", meshes["abdomen"], materials["abdomen"], (-0.14, 0.0, 0.0)),
        ("head", meshes["head"], materials["body"], (profile.head_x, 0.0, 0.01)),
        ("eye_L", meshes["eye"], materials["eye"], (eye_x, eye_y, eye_z)),
        ("eye_R", meshes["eye"], materials["eye"], (eye_x, -eye_y, eye_z)),
    ]
    for suffix, mesh, material, location in parts:
        obj = bpy.data.objects.new(f"agent_{agent_id}_{suffix}", mesh)
        collection.objects.link(obj)
        obj.parent = parent
        obj.location = location
        if material not in list(mesh.materials):
            mesh.materials.append(material)

    # Six legs (three per side), angled down and outward with fore/aft spread.
    leg_specs = ((0.06, 0.55), (-0.06, 0.0), (-0.16, -0.55))
    for leg_index, (hip_x, spread) in enumerate(leg_specs):
        for side_name, side in (("L", 1), ("R", -1)):
            direction = Vector((spread, side * 0.85, -0.8)).normalized()
            leg = bpy.data.objects.new(
                f"agent_{agent_id}_leg_{side_name}{leg_index}", meshes["leg"]
            )
            collection.objects.link(leg)
            leg.parent = parent
            leg.location = Vector((hip_x, side * profile.leg_hip_y, -0.04)) + direction * 0.09
            leg.rotation_mode = "QUATERNION"
            leg.rotation_quaternion = direction.to_track_quat("X", "Z")
            leg.scale = (profile.leg_length, 1.0, 1.0)

    # Short antennae angled forward and outward from the head.
    for side_name, side in (("L", 1), ("R", -1)):
        direction = Vector((0.85, side * 0.45, 0.35)).normalized()
        antenna = bpy.data.objects.new(
            f"agent_{agent_id}_antenna_{side_name}", meshes["leg"]
        )
        collection.objects.link(antenna)
        antenna.parent = parent
        antenna.location = Vector((profile.head_x + 0.05, side * 0.04, 0.06)) + direction * 0.05
        antenna.rotation_mode = "QUATERNION"
        antenna.rotation_quaternion = direction.to_track_quat("X", "Z")
        antenna.scale = (0.55 * profile.antenna_length, 0.8, 0.8)

    wings: dict[str, bpy.types.Object] = {}
    for side_name, side in (("L", 1), ("R", -1)):
        wing = bpy.data.objects.new(f"agent_{agent_id}_wing_{side_name}", meshes[f"wing_{side_name}"])
        collection.objects.link(wing)
        wing.parent = parent
        wing.location = (0.05, side * 0.06, 0.10)
        wings[side_name] = wing
        # Veins ride on the wing object, so they follow the flap animation.
        vein = bpy.data.objects.new(
            f"agent_{agent_id}_vein_{side_name}", meshes[f"vein_{side_name}"]
        )
        collection.objects.link(vein)
        vein.parent = wing
        vein.location = (0.0, 0.0, 0.004)
    return parent, wings["L"], wings["R"]


def setup_scene(width: int, height: int, camera_scale: float = 1.0) -> None:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.015, 0.025, 0.04, 1.0)
    background.inputs["Strength"].default_value = 0.6

    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("Sun", sun_data)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(50), 0, math.radians(35))

    fill_data = bpy.data.lights.new("Fill", type="AREA")
    fill_data.energy = 180.0
    fill_data.shape = "RECTANGLE"
    fill_data.size = 5.0
    fill = bpy.data.objects.new("Fill", fill_data)
    bpy.context.collection.objects.link(fill)
    fill.location = (0, -4, 5)

    bpy.ops.mesh.primitive_plane_add(size=14, location=(0, 0, -1.55))
    ground = bpy.context.object
    ground.name = "Ground"
    ground_material = make_material("Ground", (0.035, 0.05, 0.065), roughness=0.95)
    ground.data.materials.append(ground_material)

    camera_data = bpy.data.cameras.new("Camera")
    camera_data.lens = 42
    camera = bpy.data.objects.new("Camera", camera_data)
    bpy.context.collection.objects.link(camera)
    camera.location = Vector((8.5, -12.5, 6.5)) * camera_scale
    camera.rotation_mode = "QUATERNION"
    direction = Vector((0, 0, 0)) - camera.location
    camera.rotation_quaternion = direction.to_track_quat("-Z", "Y")
    scene.camera = camera
    # Aim the fill light at the swarm centre too.
    fill.rotation_mode = "QUATERNION"
    fill.rotation_quaternion = (Vector((0, 0, 0)) - fill.location).to_track_quat("-Z", "Y")


def main() -> None:
    args = parse_args()
    validate_args(args)
    still_steps = parse_still_steps(args.stills)
    data = load_trajectory(args.trajectory)
    steps = [s for s in sorted(data) if args.start_step <= s <= args.end_step]
    if not steps:
        raise SystemExit("no trajectory steps in requested range")
    validate_still_steps(still_steps, steps)
    validate_agent_frame_coverage(steps, data, args.agents)
    predator_data = load_selected_predator_frames(
        args.predator_trajectory, steps, data
    )
    args.output_dir = prepare_output_dir(args.output_dir)

    clear_scene()
    setup_scene(args.width, args.height, args.camera_scale)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = selected_frame_range(steps)
    scene.render.fps = 24

    agent_ids = sorted({row["id"] for step in steps for row in data[step]})[: args.agents]
    # A species recorded in the trajectory wins; otherwise assign by mode.
    recorded_species: dict[int, str] = {}
    recorded_roles: dict[int, str] = {}
    for step in steps:
        for row in data[step]:
            recorded = row.get("species")
            if recorded in PROFILES and row["id"] not in recorded_species:
                recorded_species[row["id"]] = recorded
            role = row.get("role")
            if role and row["id"] not in recorded_roles:
                recorded_roles[row["id"]] = role
    species_by_agent = {
        agent_id: recorded_species.get(
            agent_id,
            assign_species(agent_id, args.species_mode, args.mosquito_fraction, args.seed),
        )
        for agent_id in agent_ids
    }
    assets = {
        name: make_species_assets(PROFILES[name])
        for name in sorted(set(species_by_agent.values()))
    }
    insects = {
        agent_id: build_insect(
            agent_id,
            *assets[species_by_agent[agent_id]],
            bpy.context.collection,
            PROFILES[species_by_agent[agent_id]],
        )
        for agent_id in agent_ids
    }
    # Leaders are drawn larger so their role is readable in a crowd; this is
    # a presentation cue, not a simulated size difference.
    for agent_id, (parent, _wing_l, _wing_r) in insects.items():
        if recorded_roles.get(agent_id) == "leader":
            parent.scale = tuple(scale * 1.35 for scale in parent.scale)

    bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
    for step in steps:
        rows = {row["id"]: row for row in data[step] if row["id"] in insects}
        frame = step
        for agent_id, (parent, wing_l, wing_r) in insects.items():
            row = rows.get(agent_id)
            if row is None:
                continue
            parent.location = (row["pos"] - CENTER) * SCALE
            velocity: Vector = row["vel"]
            if velocity.length > 1e-9:
                parent.rotation_quaternion = velocity.to_track_quat("X", "Z")
            parent.keyframe_insert(data_path="location", frame=frame)
            parent.keyframe_insert(data_path="rotation_quaternion", frame=frame)
            profile = PROFILES[species_by_agent[agent_id]]
            for wing, side in ((wing_l, "left"), (wing_r, "right")):
                wing.rotation_euler = (
                    wing_flap_angle(
                        row["time"],
                        agent_id,
                        side,
                        flap_frequency_hz=(
                            args.flap_hz if args.flap_hz is not None else profile.flap_frequency_hz
                        ),
                        amplitude=profile.flap_amplitude,
                        base_angle=profile.flap_base_angle,
                        seed=args.seed,
                    ),
                    0.0,
                    math.radians(-12 if side == "left" else 12),
                )
                wing.keyframe_insert(data_path="rotation_euler", frame=frame)

    if predator_data is not None:
        predator_profile = PROFILES["mosquito"]
        predator_meshes, predator_materials = make_species_assets(predator_profile)
        for key in ("body", "abdomen", "leg"):
            principled = predator_materials[key].node_tree.nodes["Principled BSDF"]
            # Banded body/abdomen materials feed Base Color from a ramp, so
            # recolour both the principled default and the ramp endpoints.
            principled.inputs["Base Color"].default_value = (0.16, 0.02, 0.02, 1.0)
            for node in predator_materials[key].node_tree.nodes:
                if node.type == "VALTORGB":
                    for element in node.color_ramp.elements:
                        element.color = (0.10, 0.015, 0.015, 1.0)
        predator_parent, predator_wing_l, predator_wing_r = build_insect(
            9999,
            predator_meshes,
            predator_materials,
            bpy.context.collection,
            predator_profile,
        )
        predator_parent.scale = tuple(scale * 2.6 for scale in predator_parent.scale)
        for step in steps:
            row = predator_data.get(step)
            if row is None:
                continue
            predator_parent.location = (row["pos"] - CENTER) * SCALE
            if row["vel"].length > 1e-9:
                predator_parent.rotation_quaternion = row["vel"].to_track_quat("X", "Z")
            predator_parent.keyframe_insert(data_path="location", frame=step)
            predator_parent.keyframe_insert(data_path="rotation_quaternion", frame=step)
            for wing, side in ((predator_wing_l, "left"), (predator_wing_r, "right")):
                wing.rotation_euler = (
                    wing_flap_angle(
                        row["time"], 9999, side,
                        flap_frequency_hz=14.0, amplitude=0.7, base_angle=0.1,
                        seed=args.seed,
                    ),
                    0.0,
                    math.radians(-12 if side == "left" else 12),
                )
                wing.keyframe_insert(data_path="rotation_euler", frame=step)

    if still_steps is not None:
        for step in still_steps:
            scene.frame_set(step)
            scene.render.filepath = str(args.output_dir / f"still_{step:06d}.png")
            scene.render.image_settings.file_format = "PNG"
            bpy.ops.render.render(write_still=True)
            print(f"rendered still step={step} -> {scene.render.filepath}")
    elif args.format == "mp4":
        # Blender 5 no longer encodes video internally; render PNG frames and
        # encode with an external ffmpeg when one is available.
        frames_dir = args.output_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(frames_dir / "frame_")
        scene.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(animation=True)
        import shutil
        import subprocess

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            for candidate in (
                Path("C:/msys64/ucrt64/bin/ffmpeg.exe"),
                Path("C:/ffmpeg/bin/ffmpeg.exe"),
            ):
                if candidate.exists():
                    ffmpeg = str(candidate)
                    break
        if ffmpeg is None:
            print(f"ffmpeg not found; PNG frames remain in {frames_dir}")
        else:
            video_path = args.output_dir / "swarm.mp4"
            command = [
                ffmpeg,
                "-y",
                "-framerate",
                str(scene.render.fps),
                "-i",
                str(frames_dir / "frame_%04d.png"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                str(video_path),
            ]
            subprocess.run(command, check=True)
            print(f"encoded video -> {video_path}")
    else:
        frames_dir = args.output_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(frames_dir / "frame_")
        scene.render.image_settings.file_format = "PNG"
        bpy.ops.render.render(animation=True)
        print(f"rendered PNG frames -> {frames_dir}")


if __name__ == "__main__":
    main()
