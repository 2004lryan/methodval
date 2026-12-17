"""Shared helpers: result rows and input checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Quantity:
    """One reported number with its formula and its source."""

    name: str
    value: float | int | str | None
    formula: str
    source: str
    note: str = ""

    def formatted(self, digits: int = 5) -> str:
        return fmt(self.value, digits)


def fmt(value, digits: int = 5) -> str:
    """Format a number with ``digits`` significant digits; pass other values through."""
    if value is None:
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if math.isnan(v):
            return "n/a"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        if v == 0:
            return "0"
        if abs(v) >= 1e6 or abs(v) < 1e-4:
            return f"{v:.{digits - 1}e}"
        return f"{v:.{digits}g}"
    return str(value)


def as_float_array(values: Iterable, name: str) -> np.ndarray:
    arr = np.asarray(list(values) if not hasattr(values, "__array__") else values, dtype=float)
    arr = arr.ravel()
    if arr.size == 0:
        raise ValueError(f"{name}: no values")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: values must be finite numbers")
    return arr


def sd(values: np.ndarray) -> float:
    """Sample standard deviation (n - 1 denominator)."""
    return float(np.std(values, ddof=1)) if values.size > 1 else float("nan")
