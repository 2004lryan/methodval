"""Linear response (ICH Q2(R2) 3.2.2.1): least-squares calibration line.

Ordinary least squares, or weighted least squares with weights 1/x or 1/x^2.
Weights are rescaled to a mean of 1, so the weighted residual standard
deviation stays on the response scale of an average point; slope, intercept
and their standard errors do not depend on that scaling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import clauses
from ._common import Quantity, as_float_array

WEIGHTS = ("1", "1/x", "1/x2")


@dataclass(frozen=True)
class LackOfFit:
    """Lack-of-fit F test against pure error from replicate levels."""

    ss_lack_of_fit: float
    ss_pure_error: float
    df_lack_of_fit: int
    df_pure_error: int
    f: float
    p_value: float


@dataclass
class LinearityResult:
    concentration: np.ndarray
    response: np.ndarray
    weights: np.ndarray
    weighting: str
    alpha: float
    slope: float
    intercept: float
    se_slope: float
    se_intercept: float
    slope_ci: tuple[float, float]
    intercept_ci: tuple[float, float]
    r: float
    r_squared: float
    residual_sd: float
    df: int
    fitted: np.ndarray = field(repr=False)
    residuals: np.ndarray = field(repr=False)
    lack_of_fit: LackOfFit | None
    lack_of_fit_reason: str

    @property
    def n(self) -> int:
        return int(self.concentration.size)

    @property
    def levels(self) -> np.ndarray:
        return np.unique(self.concentration)

    @property
    def calibration_range(self) -> tuple[float, float]:
        return float(self.concentration.min()), float(self.concentration.max())

    @property
    def weighted_residuals(self) -> np.ndarray:
        return np.sqrt(self.weights) * self.residuals

    def back_calculated(self) -> pd.DataFrame:
        """Back-calculated concentration and relative error, per level."""
        x_hat = (self.response - self.intercept) / self.slope
        df = pd.DataFrame({"concentration": self.concentration, "back_calculated": x_hat})
        out = df.groupby("concentration", sort=True).agg(
            n=("back_calculated", "size"), mean_back_calculated=("back_calculated", "mean")
        )
        out["relative_error_pct"] = np.where(
            out.index.values != 0,
            100.0 * (out["mean_back_calculated"].values - out.index.values)
            / np.where(out.index.values != 0, out.index.values, 1.0),
            np.nan,
        )
        return out.reset_index()

    def quantities(self) -> list[Quantity]:
        lo, hi = self.calibration_range
        conf = f"{100 * (1 - self.alpha):g}%"
        wnote = {
            "1": "unweighted (ordinary least squares)",
            "1/x": "weighted least squares, w = 1/x, rescaled to mean 1",
            "1/x2": "weighted least squares, w = 1/x^2, rescaled to mean 1",
        }[self.weighting]
        rows = [
            Quantity("Number of determinations", self.n, "n",
                     clauses.q2("3.2.2.1")),
            Quantity("Number of concentration levels", int(self.levels.size), "k",
                     clauses.q2("3.2.2.1"),
                     "The guideline recommends a minimum of five concentrations."),
            Quantity("Weighting", wnote, "minimise sum of w_i (y_i - a - b x_i)^2",
                     clauses.stat("least-squares regression", "3.2.2.1")),
            Quantity("Slope", self.slope, "b = sum w (x - xw)(y - yw) / sum w (x - xw)^2",
                     clauses.q2("3.2.2.1")),
            Quantity(f"Slope, {conf} confidence interval", _ci(self.slope_ci),
                     "b +/- t(1 - alpha/2, n - 2) SE(b)",
                     clauses.stat("t interval for a regression coefficient", "3.2.2.1")),
            Quantity("y-intercept", self.intercept, "a = yw - b xw", clauses.q2("3.2.2.1")),
            Quantity(f"y-intercept, {conf} confidence interval", _ci(self.intercept_ci),
                     "a +/- t(1 - alpha/2, n - 2) SE(a)",
                     clauses.stat("t interval for a regression coefficient", "3.2.2.1")),
            Quantity("Correlation coefficient r", self.r,
                     "r = sign(b) sqrt(R^2)", clauses.q2("3.2.2.1")),
            Quantity("Coefficient of determination R^2", self.r_squared,
                     "R^2 = 1 - sum w e^2 / sum w (y - yw)^2", clauses.q2("3.2.2.1")),
            Quantity("Residual standard deviation s(y/x)", self.residual_sd,
                     "s = sqrt(sum w e^2 / (n - 2))",
                     clauses.stat("residual standard deviation", "3.2.2.1"),
                     "Also the sigma of the calibration-curve approach in 3.2.3.3 when the "
                     "curve covers the range of the DL and QL."),
        ]
        if self.lack_of_fit is not None:
            lof = self.lack_of_fit
            rows += [
                Quantity("Lack-of-fit F", lof.f,
                         "F = [SS_LOF / (k - 2)] / [SS_PE / (n - k)]",
                         clauses.stat("lack-of-fit F test against pure error", "3.2.2.1"),
                         "Analysis of the deviation of the data points from the regression "
                         "line; needs replicate determinations at some levels."),
                Quantity("Lack-of-fit degrees of freedom", f"{lof.df_lack_of_fit}, {lof.df_pure_error}",
                         "(k - 2, n - k)", clauses.stat("lack-of-fit F test", "3.2.2.1")),
                Quantity("Lack-of-fit p-value", lof.p_value, "P(F(k - 2, n - k) > F)",
                         clauses.stat("lack-of-fit F test", "3.2.2.1"),
                         "A small p-value indicates curvature or another systematic misfit "
                         "beyond replicate scatter. It is not an acceptance criterion."),
            ]
        else:
            rows.append(Quantity("Lack-of-fit F", None, "needs replicate levels",
                                 clauses.stat("lack-of-fit F test", "3.2.2.1"),
                                 self.lack_of_fit_reason))
        rows.append(Quantity("Calibration range studied", f"{lo:g} to {hi:g}",
                             "lowest to highest concentration level",
                             clauses.q2("3.2.1")))
        return rows


def _ci(ci: tuple[float, float]) -> str:
    from ._common import fmt

    return f"{fmt(ci[0])} to {fmt(ci[1])}"


def _weights(x: np.ndarray, weighting: str) -> np.ndarray:
    if weighting not in WEIGHTS:
        raise ValueError(f"weighting must be one of {WEIGHTS}, got {weighting!r}")
    if weighting == "1":
        return np.ones_like(x)
    if np.any(x <= 0):
        raise ValueError(f"weighting {weighting} needs all concentrations > 0")
    w = 1.0 / x if weighting == "1/x" else 1.0 / x**2
    return w / w.mean()


def fit_linearity(concentration, response, weighting: str = "1",
                  alpha: float = 0.05) -> LinearityResult:
    """Fit a straight calibration line and compute the statistics of ICH Q2(R2) 3.2.2.1.

    Parameters
    ----------
    concentration, response
        One value per determination. Repeated concentrations are replicates;
        they make the lack-of-fit test possible.
    weighting
        ``"1"`` (ordinary least squares), ``"1/x"`` or ``"1/x2"``.
    alpha
        Confidence intervals are 100(1 - alpha)%.
    """
    x = as_float_array(concentration, "concentration")
    y = as_float_array(response, "response")
    if x.size != y.size:
        raise ValueError("concentration and response must have the same length")
    if x.size < 3:
        raise ValueError("at least 3 determinations are needed")
    if np.unique(x).size < 2:
        raise ValueError("at least 2 distinct concentrations are needed")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    w = _weights(x, weighting)
    n = x.size
    xw = np.sum(w * x) / np.sum(w)
    yw = np.sum(w * y) / np.sum(w)
    sxx = np.sum(w * (x - xw) ** 2)
    sxy = np.sum(w * (x - xw) * (y - yw))
    slope = sxy / sxx
    intercept = yw - slope * xw
    fitted = intercept + slope * x
    resid = y - fitted
    df = n - 2
    ss_res = float(np.sum(w * resid**2))
    s2 = ss_res / df if df > 0 else float("nan")
    s = float(np.sqrt(s2))
    se_slope = float(np.sqrt(s2 / sxx))
    se_intercept = float(np.sqrt(s2 * (1.0 / np.sum(w) + xw**2 / sxx)))
    t = stats.t.ppf(1 - alpha / 2, df) if df > 0 else float("nan")
    ss_tot = float(np.sum(w * (y - yw) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    r = float(np.sign(slope) * np.sqrt(max(r2, 0.0)))

    lof, reason = _lack_of_fit(x, y, w, ss_res)
    return LinearityResult(
        concentration=x, response=y, weights=w, weighting=weighting, alpha=alpha,
        slope=float(slope), intercept=float(intercept),
        se_slope=se_slope, se_intercept=se_intercept,
        slope_ci=(float(slope - t * se_slope), float(slope + t * se_slope)),
        intercept_ci=(float(intercept - t * se_intercept), float(intercept + t * se_intercept)),
        r=r, r_squared=float(r2), residual_sd=s, df=df,
        fitted=fitted, residuals=resid,
        lack_of_fit=lof, lack_of_fit_reason=reason,
    )


def _lack_of_fit(x, y, w, ss_res) -> tuple[LackOfFit | None, str]:
    levels, inverse = np.unique(x, return_inverse=True)
    k = levels.size
    n = x.size
    if n - k < 1:
        return None, "No replicate determinations, so pure error cannot be estimated."
    if k < 3:
        return None, "At least 3 concentration levels are needed for the lack-of-fit test."
    ss_pe = 0.0
    for j in range(k):
        m = inverse == j
        if m.sum() > 1:
            wj, yj = w[m], y[m]
            ss_pe += float(np.sum(wj * (yj - np.sum(wj * yj) / np.sum(wj)) ** 2))
    df_lof, df_pe = k - 2, n - k
    ss_lof = ss_res - ss_pe
    if ss_pe <= 0:
        return None, "Replicates are identical, so the pure-error variance is zero."
    f = (ss_lof / df_lof) / (ss_pe / df_pe)
    p = float(stats.f.sf(f, df_lof, df_pe))
    return LackOfFit(float(ss_lof), float(ss_pe), df_lof, df_pe, float(f), p), ""
