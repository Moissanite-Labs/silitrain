"""Fail-closed validation, strict JSON I/O, and shared algebraic constants for silitrain."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

GOLDEN_RATIO_CONJ: float = (math.sqrt(5.0) - 1.0) / 2.0
STEP_RATIO_DIV_CAP: float = 1.5
EXIT_COS_MIN: float = 0.75
VALVE_RMS_FLOOR: float = 0.05
A16_INFO_POSITIONS: tuple[int, ...] = (3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15)


class SiliTrainError(ValueError):
    """Fail-closed domain error with stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        self.message = str(message)
        super().__init__(f"[{self.code}] {self.message}")


def require(condition: bool, code: str, message: str) -> None:
    """Raise SiliTrainError when condition is false (never bare assert)."""
    if not condition:
        raise SiliTrainError(code, message)


def validate_seed(seed: int) -> int:
    """Validate explicit integer seed (rejecting bool and non-int)."""
    require(isinstance(seed, int) and not isinstance(seed, bool), "BAD_SEED", f"Expected int seed, got {type(seed).__name__}")
    return int(seed)


def require_finite(value: float, name: str) -> float:
    """Validate finite real number (rejecting bool, NaN, and Inf)."""
    require(not isinstance(value, bool), "BAD_NUMERIC_TYPE", f"{name} must be numeric, not bool")
    val = float(value)
    require(math.isfinite(val), "NONFINITE_VALUE", f"{name} must be finite, got {value}")
    return val


def require_positive(value: float, name: str) -> float:
    """Validate finite strictly positive float."""
    val = require_finite(value, name)
    require(val > 0.0, "NONPOSITIVE_VALUE", f"{name} must be > 0, got {val}")
    return val


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize obj deterministically to UTF-8 LF JSON bytes."""
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase SHA-256 hex digest."""
    return hashlib.sha256(data).hexdigest()


def _reject_bad_json_constant(token: str) -> Any:
    raise SiliTrainError("JSON_BAD_CONSTANT", f"Non-standard JSON constant forbidden: {token}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(k not in out, "JSON_DUP_KEY", f"Duplicate JSON key forbidden: {k}")
        out[k] = v
    return out


def _check_finite_json(obj: Any) -> None:
    if isinstance(obj, float):
        require(math.isfinite(obj), "JSON_NONFINITE", f"Non-finite float in JSON: {obj}")
    elif isinstance(obj, list):
        for item in obj:
            _check_finite_json(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            _check_finite_json(val)


def load_json_strict(path: Path) -> Any:
    """Load JSON strictly without following symlinks, rejecting CRLF, NaN/Inf, and duplicate keys."""
    require(not path.is_symlink(), "JSON_SYMLINK", f"Refusing symlink JSON path: {path}")
    raw = path.read_bytes()
    require(b"\r" not in raw, "JSON_CRLF", f"CRLF forbidden in JSON: {path}")
    parsed = json.loads(
        raw.decode("utf-8"),
        parse_constant=_reject_bad_json_constant,
        object_pairs_hook=_reject_dup_keys,
    )
    _check_finite_json(parsed)
    return parsed


def write_json_strict(path: Path, obj: Any) -> None:
    """Write formatted LF-only JSON file atomically without NaN/Inf."""
    _check_finite_json(obj)
    payload = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp_path.write_bytes(payload)
    os.replace(tmp_path, path)
