"""Calibration and residual plots (matplotlib, no display needed)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .linearity import LinearityResult

_BLUE = "#1f5f99"
_GREY = "#6b6b6b"


def residual_figure(result: LinearityResult) -> Figure:
    """Two panels: data with the fitted line, and residuals against concentration.

    For a weighted fit the right panel shows weighted residuals sqrt(w) * e, the
    quantity whose scatter should look constant if the weights are right.
    """
    fig = Figure(figsize=(9.0, 3.6), dpi=100, layout="constrained")
    ax1, ax2 = fig.subplots(1, 2)
    x, y = result.concentration, result.response
    xs = np.linspace(min(0.0, x.min()), x.max() * 1.05, 200)
    ax1.plot(x, y, "o", color=_BLUE, ms=4.5, label="determinations")
    ax1.plot(xs, result.intercept + result.slope * xs, "-", color=_GREY, lw=1.2,
             label="least-squares line")
    ax1.set_xlabel("Concentration")
    ax1.set_ylabel("Response")
    ax1.set_title("Response", fontsize=11)
    ax1.legend(frameon=False, fontsize=8)

    weighted = result.weighting != "1"
    res = result.weighted_residuals if weighted else result.residuals
    ax2.axhline(0.0, color=_GREY, lw=1.0)
    ax2.plot(x, res, "o", color=_BLUE, ms=4.5)
    levels = result.levels
    means = [res[x == lv].mean() for lv in levels]
    if levels.size < x.size:
        ax2.plot(levels, means, "-", color=_BLUE, lw=0.8, alpha=0.6, label="level mean")
        ax2.legend(frameon=False, fontsize=8)
    ax2.set_xlabel("Concentration")
    ax2.set_ylabel("Weighted residual sqrt(w) e" if weighted else "Residual e = y - (a + b x)")
    ax2.set_title("Residuals", fontsize=11)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    return fig


def save_residual_plot(result: LinearityResult, path: str | Path) -> Path:
    """Write the calibration and residual plot; the format follows the suffix (.png or .svg)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in (".png", ".svg"):
        raise ValueError("plot file must end in .png or .svg")
    fig = residual_figure(result)
    fig.savefig(path, format=suffix[1:], dpi=150 if suffix == ".png" else None,
                metadata=_metadata(suffix))
    return path


def figure_bytes(fig: Figure, fmt: str = "png") -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=150 if fmt == "png" else None,
                metadata=_metadata("." + fmt))
    return buf.getvalue()


def _metadata(suffix: str) -> dict:
    # Leave out software and date stamps so the same data give the same file.
    if suffix == ".svg":
        return {"Date": None, "Creator": None}
    return {"Software": None}
