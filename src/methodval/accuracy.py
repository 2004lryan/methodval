"""Accuracy (ICH Q2(R2) 3.3.1.4): recovery and bias with t-based confidence intervals."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import clauses
from ._common import Quantity, as_float_array, fmt, sd


def t_interval(values: np.ndarray, alpha: float) -> tuple[float, float, float, float]:
    """Mean, SD and the two-sided 100(1 - alpha)% t interval of the mean."""
    n = values.size
    m = float(values.mean())
    s = sd(values)
    if n < 2:
        return m, s, float("nan"), float("nan")
    h = stats.t.ppf(1 - alpha / 2, n - 1) * s / np.sqrt(n)
    return m, s, m - h, m + h


@dataclass
class AccuracyResult:
    alpha: float
    table: pd.DataFrame = field(repr=False)
    n: int
    mean_recovery: float
    sd_recovery: float
    recovery_ci: tuple[float, float]
    mean_bias_pct: float

    def quantities(self) -> list[Quantity]:
        conf = f"{100 * (1 - self.alpha):g}%"
        src = clauses.q2("3.3.1.4")
        levels = len(self.table)
        return [
            Quantity("Determinations / levels", f"{self.n} / {levels}", "n / k", src,
                     "The guideline gives 3 concentrations x 3 replicates as an example."),
            Quantity("Mean recovery, all determinations (%)", self.mean_recovery,
                     "mean of R_i = 100 x measured_i / nominal_i", src,
                     "Pools levels; read with the per-level table, since a bias that "
                     "changes with level is hidden in the pooled mean."),
            Quantity(f"Mean recovery, {conf} confidence interval (%)",
                     f"{fmt(self.recovery_ci[0])} to {fmt(self.recovery_ci[1])}",
                     "mean(R) +/- t(1 - alpha/2, n - 1) SD(R) / sqrt(n)",
                     clauses.stat("t interval for a mean", "3.3.1.4"),
                     "The observed interval should be compatible with the accuracy acceptance "
                     "criterion."),
            Quantity("SD of recovery (%)", self.sd_recovery, "sample SD of R_i", src),
            Quantity("Mean relative bias (%)", self.mean_bias_pct, "mean(R) - 100", src),
        ]


def recovery(nominal, measured, level=None, alpha: float = 0.05) -> AccuracyResult:
    """Percent recovery per level and overall.

    Parameters
    ----------
    nominal
        Known (added or reference) amount for each determination.
    measured
        Amount found by the procedure for each determination.
    level
        Optional label grouping determinations into levels; by default the nominal value.
    """
    t_ = as_float_array(nominal, "nominal")
    m_ = as_float_array(measured, "measured")
    if t_.size != m_.size:
        raise ValueError("nominal and measured must have the same length")
    if np.any(t_ == 0):
        raise ValueError("nominal values must be non-zero to compute a recovery")
    if t_.size < 2:
        raise ValueError("at least 2 determinations are needed")
    lv = t_ if level is None else np.asarray(list(level) if not hasattr(level, "__array__") else level).ravel()
    if lv.size != t_.size:
        raise ValueError("level must have the same length as nominal")
    rec = 100.0 * m_ / t_
    df = pd.DataFrame({"level": lv, "nominal": t_, "measured": m_, "recovery": rec,
                       "bias": m_ - t_})
    rows = []
    for key, g in df.groupby("level", sort=True):
        r = g["recovery"].to_numpy()
        mean_r, sd_r, lo, hi = t_interval(r, alpha)
        b = g["bias"].to_numpy()
        mean_b, _, blo, bhi = t_interval(b, alpha)
        rows.append({
            "level": key, "n": int(r.size), "mean_nominal": float(g["nominal"].mean()),
            "mean_measured": float(g["measured"].mean()),
            "mean_recovery_pct": mean_r, "sd_recovery_pct": sd_r,
            "recovery_ci_low": lo, "recovery_ci_high": hi,
            "mean_bias": mean_b, "bias_ci_low": blo, "bias_ci_high": bhi,
            "bias_pct": mean_r - 100.0,
        })
    table = pd.DataFrame(rows)
    mean_r, sd_r, lo, hi = t_interval(rec, alpha)
    return AccuracyResult(alpha=alpha, table=table, n=int(rec.size), mean_recovery=mean_r,
                          sd_recovery=sd_r, recovery_ci=(lo, hi), mean_bias_pct=mean_r - 100.0)
