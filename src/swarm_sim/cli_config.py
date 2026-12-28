"""Shared loading and validation for experiment-runner JSON configs.

The experiment CLIs accept a user-supplied JSON file that is unpacked into a
``FlightParams`` or ``BoidsParams`` instance.  Reading, JSON parsing and
dataclass construction are system boundaries, so failures are reported as
clean ``SystemExit`` messages instead of raw tracebacks.  Configs are read as
``utf-8-sig`` so a Windows BOM (Notepad/PowerShell defaults) is tolerated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_nonstandard_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value}")


def load_experiment_params(path: Path | str, params_cls: type[T], label: str) -> T:
    """Read a JSON config and construct ``params_cls``; exit with a message on error."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise SystemExit(f"cannot read config {path}: {error}") from error
    except UnicodeDecodeError as error:
        raise SystemExit(f"config {path} is not valid UTF-8") from error
    try:
        data = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_nonstandard_constant,
        )
    except RecursionError as error:
        raise SystemExit(
            f"invalid JSON in config {path}: excessive nesting"
        ) from error
    except ValueError as error:
        raise SystemExit(f"invalid JSON in config {path}: {error}") from error
    if not isinstance(data, dict):
        raise SystemExit(
            f"invalid {label} config {path}: top-level JSON value must be an object"
        )
    try:
        return params_cls(**data)
    except (OverflowError, TypeError, ValueError) as error:
        raise SystemExit(f"invalid {label} config {path}: {error}") from error
