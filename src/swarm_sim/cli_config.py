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
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise SystemExit(f"invalid JSON in config {path}: {error}") from error
    try:
        return params_cls(**data)
    except (TypeError, ValueError) as error:
        raise SystemExit(f"invalid {label} config {path}: {error}") from error
