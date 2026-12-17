"""Detection limit (DL) and quantitation limit (QL), ICH Q2(R2) 3.2.3.

Approaches implemented:

* standard deviation of the blank and the slope (3.2.3.3): DL = 3.3 sigma / S, QL = 10 sigma / S
* calibration curve (3.2.3.3), sigma = residual standard deviation of the regression line
* calibration curve (3.2.3.3), sigma = standard deviation of the y-intercepts of
  several independent regression lines
* signal-to-noise (3.2.3.2): 3:1 for DL, at least 10:1 for QL

Visual evaluation (3.2.3.1) and direct validation of the QL by accuracy and
precision (3.2.3.4) need no formula here. Whatever the approach, 3.2.3.5 asks
for the limit to be reported together with the approach, and an estimated
limit to be confirmed with samples at or near it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import clauses
from ._common import Quantity, as_float_array, sd
from .linearity import LinearityResult, fit_linearity

DL_FACTOR = 3.3
QL_FACTOR = 10.0
SN_DL = 3.0
SN_QL = 10.0

CONFIRM_NOTE = (
    "An estimated limit should be confirmed by analysing samples at or near it, "
    "and the approach reported with the limit (ICH Q2(R2) 3.2.3.5)."
)


@dataclass
class DetectionLimits:
    approach: str
    dl: float
    ql: float
    source: str
    sigma: float | None = None
    slope: float | None = None
    n: int | None = None
    sigma_description: str = ""
    note: str = ""
    table: pd.DataFrame | None = field(default=None, repr=False)

    def quantities(self) -> list[Quantity]:
        rows = []
        if self.sigma is not None:
            rows.append(Quantity(f"sigma ({self.approach})", self.sigma, self.sigma_description,
                                 self.source, f"n = {self.n}" if self.n else ""))
            rows.append(Quantity(f"Slope S ({self.approach})", self.slope,
                                 "slope of the calibration line", self.source))
            dl_formula, ql_formula = "DL = 3.3 sigma / S", "QL = 10 sigma / S"
        else:
            dl_formula = "c x 3 / (S/N), from the level whose S/N is closest to 3"
            ql_formula = "c x 10 / (S/N), from the level whose S/N is closest to 10"
        rows.append(Quantity(f"DL ({self.approach})", self.dl, dl_formula, self.source,
                             self.note))
        rows.append(Quantity(f"QL ({self.approach})", self.ql, ql_formula, self.source,
                             CONFIRM_NOTE))
        return rows


def _check_slope(slope: float) -> float:
    slope = float(slope)
    if not np.isfinite(slope) or slope == 0:
        raise ValueError("slope must be a finite non-zero number")
    return abs(slope)


def from_blank(blank_responses, slope: float) -> DetectionLimits:
    """sigma = standard deviation of blank responses; S = calibration slope."""
    b = as_float_array(blank_responses, "blank responses")
    if b.size < 2:
        raise ValueError("at least 2 blank responses are needed")
    s = _check_slope(slope)
    sigma = sd(b)
    return DetectionLimits(
        approach="SD of the blank", dl=DL_FACTOR * sigma / s, ql=QL_FACTOR * sigma / s,
        source=clauses.q2("3.2.3.3") + ", Based on the Standard Deviation of the Blank",
        sigma=sigma, slope=float(slope), n=int(b.size),
        sigma_description="sample SD of blank responses (n - 1 denominator)",
    )


def from_residual_sd(calibration: LinearityResult) -> DetectionLimits:
    """sigma = residual SD of a calibration line fitted near the DL and QL."""
    if calibration.weighting != "1":
        raise ValueError("use an unweighted fit: a weighted residual SD is not a response SD")
    s = _check_slope(calibration.slope)
    sigma = calibration.residual_sd
    return DetectionLimits(
        approach="residual SD of the calibration line",
        dl=DL_FACTOR * sigma / s, ql=QL_FACTOR * sigma / s,
        source=clauses.q2("3.2.3.3") + ", Based on the Calibration Curve",
        sigma=sigma, slope=calibration.slope, n=calibration.n,
        sigma_description="s(y/x) = sqrt(sum e^2 / (n - 2))",
        note="The guideline asks for a calibration curve with samples in the range of the DL and QL.",
    )


def from_intercepts(concentration, response, curve) -> DetectionLimits:
    """sigma = SD of the y-intercepts of independent calibration lines; S = mean slope."""
    x = as_float_array(concentration, "concentration")
    y = as_float_array(response, "response")
    c = np.asarray(list(curve) if not hasattr(curve, "__array__") else curve).ravel()
    if not (x.size == y.size == c.size):
        raise ValueError("concentration, response and curve must have the same length")
    rows = []
    for cid in pd.unique(c):
        m = c == cid
        fit = fit_linearity(x[m], y[m])
        rows.append({"curve": cid, "n": int(m.sum()), "slope": fit.slope,
                     "intercept": fit.intercept})
    table = pd.DataFrame(rows)
    if len(table) < 2:
        raise ValueError("at least 2 independent calibration lines are needed")
    sigma = sd(table["intercept"].to_numpy())
    slope = float(table["slope"].mean())
    s = _check_slope(slope)
    return DetectionLimits(
        approach="SD of y-intercepts",
        dl=DL_FACTOR * sigma / s, ql=QL_FACTOR * sigma / s,
        source=clauses.q2("3.2.3.3") + ", Based on the Calibration Curve",
        sigma=sigma, slope=slope, n=len(table),
        sigma_description="sample SD of the intercepts of independent lines; S = mean slope",
        note="Each line is an unweighted fit with samples in the range of the DL and QL.",
        table=table,
    )


def from_intercept_se(calibration: LinearityResult) -> DetectionLimits:
    """sigma = standard error of the intercept of one calibration line.

    A widespread substitute for the SD of intercepts of several lines. It is
    not the statistic named in ICH Q2(R2) 3.2.3.3, and the report says so.
    """
    if calibration.weighting != "1":
        raise ValueError("use an unweighted fit")
    s = _check_slope(calibration.slope)
    sigma = calibration.se_intercept
    return DetectionLimits(
        approach="SE of the intercept of one line",
        dl=DL_FACTOR * sigma / s, ql=QL_FACTOR * sigma / s,
        source=clauses.q2("3.2.3.3") + " (formula); sigma is a substitute, see note",
        sigma=sigma, slope=calibration.slope, n=calibration.n,
        sigma_description="SE(a) of one fitted line",
        note=("The guideline names the SD of y-intercepts of regression lines; the standard "
              "error of a single intercept is a different statistic, used here as a substitute."),
    )


def from_signal_to_noise(concentration, signal, noise) -> DetectionLimits:
    """Signal-to-noise approach (ICH Q2(R2) 3.2.3.2).

    ``signal`` and ``noise`` are measured on samples of known low concentration
    (noise from blanks or a baseline region around the peak). S/N = signal / noise;
    apply your own noise convention (for example a pharmacopoeial definition)
    before passing the values in.

    The DL and QL are reported two ways: the lowest tested concentration whose
    mean S/N reaches 3 (or 10), and an estimate c x 3 / (S/N) (or c x 10 / (S/N))
    from the level whose mean S/N is closest to the target ratio, which assumes
    the signal is proportional to concentration and the noise is constant.
    """
    c = as_float_array(concentration, "concentration")
    sig = as_float_array(signal, "signal")
    noi = as_float_array(noise, "noise")
    if not (c.size == sig.size == noi.size):
        raise ValueError("concentration, signal and noise must have the same length")
    if np.any(noi <= 0) or np.any(c <= 0):
        raise ValueError("noise and concentration must be > 0")
    df = pd.DataFrame({"concentration": c, "sn": sig / noi})
    table = df.groupby("concentration", sort=True).agg(n=("sn", "size"), mean_sn=("sn", "mean"))
    table = table.reset_index()
    pos = table["mean_sn"] > 0
    if not pos.any():
        raise ValueError("no positive signal-to-noise ratio")
    table["dl_estimate"] = np.where(pos, table["concentration"] * SN_DL / table["mean_sn"], np.nan)
    table["ql_estimate"] = np.where(pos, table["concentration"] * SN_QL / table["mean_sn"], np.nan)

    def nearest(target):
        t = table[pos]
        i = (np.log(t["mean_sn"]) - np.log(target)).abs().idxmin()
        return table.loc[i]

    dl_row, ql_row = nearest(SN_DL), nearest(SN_QL)
    reached_dl = table.loc[table["mean_sn"] >= SN_DL, "concentration"]
    reached_ql = table.loc[table["mean_sn"] >= SN_QL, "concentration"]
    note = (
        f"Lowest tested concentration with mean S/N >= 3: "
        f"{reached_dl.min():g}" if len(reached_dl) else "No tested concentration reached S/N 3"
    )
    note += "; " + (
        f"with mean S/N >= 10: {reached_ql.min():g}." if len(reached_ql)
        else "no tested concentration reached S/N 10."
    )
    return DetectionLimits(
        approach="signal-to-noise",
        dl=float(dl_row["dl_estimate"]), ql=float(ql_row["ql_estimate"]),
        source=clauses.q2("3.2.3.2"),
        n=int(c.size), note=note, table=table,
    )
