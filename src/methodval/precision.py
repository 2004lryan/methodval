"""Precision (ICH Q2(R2) 3.3.2): repeatability and intermediate precision.

Repeatability without a grouping factor is the sample standard deviation of
replicate determinations. With grouping factors (day, run, analyst, instrument)
the data are analysed as a fully nested random-effects model,

    y = mu + a_1 + a_2 + ... + a_L + e

with factor 1 the outermost (for example analyst) and factor L the innermost
(for example day within analyst). Variance components come from the ANOVA
(method of moments) equations, with expected mean square coefficients that hold
for balanced and unbalanced data:

    E[MS_i] = sigma_e^2 + sum_{j >= i} k_ij sigma_j^2

The components are solved from the innermost factor outwards. A negative
estimate is set to zero, the conventional truncation, and the result says so;
the truncated value is used when the next component out is solved.

Repeatability is sigma_e; intermediate precision is the square root of the sum
of all components. Confidence intervals for a standard deviation use the
chi-square distribution, with Satterthwaite's effective degrees of freedom for
the intermediate precision. RSD intervals divide the SD interval by the mean
and ignore the uncertainty of the mean.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from . import clauses
from ._common import Quantity, as_float_array, sd


CHI2_SRC = clauses.stat("chi-square interval for a standard deviation", "3.3.2.4")


def sd_interval(s: float, dof: float, alpha: float) -> tuple[float, float]:
    """Chi-square 100(1 - alpha)% confidence interval for a standard deviation."""
    if not np.isfinite(dof) or dof <= 0 or not np.isfinite(s):
        return float("nan"), float("nan")
    lo = s * np.sqrt(dof / stats.chi2.ppf(1 - alpha / 2, dof))
    hi = s * np.sqrt(dof / stats.chi2.ppf(alpha / 2, dof))
    return float(lo), float(hi)


@dataclass
class RepeatabilityResult:
    n: int
    mean: float
    sd: float
    rsd: float
    sd_ci: tuple[float, float]
    rsd_ci: tuple[float, float]
    alpha: float

    def quantities(self, label: str = "") -> list[Quantity]:
        conf = f"{100 * (1 - self.alpha):g}%"
        tag = f" ({label})" if label else ""
        src = clauses.q2("3.3.2.1")
        rec = clauses.q2("3.3.2.4")
        return [
            Quantity(f"Repeatability: determinations{tag}", self.n, "n", src,
                     "Minimum 9 determinations across the range (e.g. 3 x 3) or 6 at 100% "
                     "of the test concentration."),
            Quantity(f"Mean{tag}", self.mean, "mean of y", rec),
            Quantity(f"Repeatability SD s_r{tag}", self.sd, "sample SD, n - 1 denominator", rec),
            Quantity(f"Repeatability RSD_r (%){tag}", self.rsd, "100 x s_r / mean", rec),
            Quantity(f"s_r, {conf} confidence interval{tag}", _pair(self.sd_ci),
                     "s sqrt(nu / chi2(1 - alpha/2, nu)) to s sqrt(nu / chi2(alpha/2, nu))",
                     CHI2_SRC),
            Quantity(f"RSD_r, {conf} confidence interval (%){tag}", _pair(self.rsd_ci),
                     "100 x SD interval / mean", CHI2_SRC),
        ]


def repeatability(values, alpha: float = 0.05) -> RepeatabilityResult:
    """Repeatability from replicate determinations under the same conditions."""
    y = as_float_array(values, "values")
    if y.size < 2:
        raise ValueError("at least 2 determinations are needed")
    m = float(y.mean())
    s = sd(y)
    lo, hi = sd_interval(s, y.size - 1, alpha)
    rsd = 100.0 * s / abs(m) if m != 0 else float("nan")
    rlo, rhi = (100.0 * lo / abs(m), 100.0 * hi / abs(m)) if m != 0 else (np.nan, np.nan)
    return RepeatabilityResult(int(y.size), m, s, rsd, (lo, hi), (float(rlo), float(rhi)), alpha)


@dataclass
class Component:
    name: str
    variance_estimate: float
    variance: float
    truncated: bool
    df: float


@dataclass
class IntermediatePrecisionResult:
    factors: list[str]
    n: int
    mean: float
    alpha: float
    anova: pd.DataFrame = field(repr=False)
    components: list[Component]
    repeatability_sd: float
    repeatability_df: int
    repeatability_ci: tuple[float, float]
    ip_sd: float
    ip_df: float
    ip_ci: tuple[float, float]

    @property
    def rsd_r(self) -> float:
        return 100.0 * self.repeatability_sd / abs(self.mean)

    @property
    def rsd_ip(self) -> float:
        return 100.0 * self.ip_sd / abs(self.mean)

    @property
    def any_truncated(self) -> bool:
        return any(c.truncated for c in self.components)

    def quantities(self, label: str = "") -> list[Quantity]:
        conf = f"{100 * (1 - self.alpha):g}%"
        tag = f" ({label})" if label else ""
        ip = clauses.q2("3.3.2.2")
        rec = clauses.q2("3.3.2.4")
        anova_src = clauses.stat("nested random-effects ANOVA, method of moments", "3.3.2.2")
        design = " / ".join(self.factors)
        rows = [
            Quantity(f"Design{tag}", f"{design}; n = {self.n}",
                     "factors from outermost to innermost", ip,
                     "The guideline names days, environmental conditions, analysts and "
                     "equipment as typical variations; they need not be studied individually."),
            Quantity(f"Mean{tag}", self.mean, "grand mean of y", rec),
        ]
        for c in self.components:
            note = ""
            if c.truncated:
                note = (f"The ANOVA estimate {c.variance_estimate:.4g} was negative and is set "
                        f"to 0 (conventional truncation): the data do not show variation "
                        f"between these groups beyond the repeatability.")
            rows.append(Quantity(f"Variance component, {c.name}{tag}", c.variance,
                                 "solved from E[MS_i] = s_e^2 + sum_j k_ij s_j^2", anova_src,
                                 note))
        rows += [
            Quantity(f"Repeatability SD s_r{tag}", self.repeatability_sd,
                     "s_r = sqrt(MS_within)", rec),
            Quantity(f"Repeatability RSD_r (%){tag}", self.rsd_r, "100 x s_r / mean", rec),
            Quantity(f"s_r, {conf} confidence interval{tag}", _pair(self.repeatability_ci),
                     f"chi-square interval, nu = {self.repeatability_df}", CHI2_SRC),
            Quantity(f"Intermediate precision SD s_IP{tag}", self.ip_sd,
                     "s_IP = sqrt(s_r^2 + sum of between-group components)", ip),
            Quantity(f"Intermediate precision RSD_IP (%){tag}", self.rsd_ip,
                     "100 x s_IP / mean", rec),
            Quantity(f"s_IP, {conf} confidence interval{tag}", _pair(self.ip_ci),
                     f"chi-square interval, Satterthwaite nu = {self.ip_df:.3g}",
                     clauses.stat("chi-square interval with Satterthwaite degrees of "
                                  "freedom", "3.3.2.4")),
        ]
        return rows


def _pair(ci) -> str:
    from ._common import fmt

    return f"{fmt(ci[0])} to {fmt(ci[1])}"


def intermediate_precision(values, factors, names=None,
                           alpha: float = 0.05) -> IntermediatePrecisionResult:
    """Variance components from a one-way or nested random-effects ANOVA.

    Parameters
    ----------
    values
        Determinations at one concentration level (do not pool levels).
    factors
        A sequence of label arrays, outermost first: ``[day]`` for a one-way
        design, ``[analyst, day]`` for days nested within analysts. Inner labels
        only need to be unique within their outer group. A pandas DataFrame is
        also accepted (columns in order, outermost first).
    names
        Factor names for the report; taken from DataFrame columns when available.
    """
    y = as_float_array(values, "values")
    if isinstance(factors, pd.DataFrame):
        names = list(factors.columns) if names is None else list(names)
        cols = [factors[c].to_numpy() for c in factors.columns]
    else:
        cols = [np.asarray(f).ravel() for f in factors]
        names = [f"factor {i + 1}" for i in range(len(cols))] if names is None else list(names)
    if not cols:
        raise ValueError("at least one grouping factor is needed")
    if len(names) != len(cols):
        raise ValueError("names must match factors")
    for c in cols:
        if c.size != y.size:
            raise ValueError("each factor must have one label per value")

    L = len(cols)
    N = y.size
    # Group id at each depth: depth 0 = all data, depth i = first i factors combined.
    keys = [np.zeros(N, dtype=int)]
    for i in range(1, L + 1):
        combo = pd.MultiIndex.from_arrays([pd.Index(c).astype(str) for c in cols[:i]])
        keys.append(pd.factorize(combo)[0])
    counts = [np.bincount(k) for k in keys]
    means = [np.bincount(k, weights=y) / cnt for k, cnt in zip(keys, counts)]

    ss, dfs = [], []
    for i in range(1, L + 1):
        child_mean = means[i][keys[i]]
        parent_mean = means[i - 1][keys[i - 1]]
        ss.append(float(np.sum((child_mean - parent_mean) ** 2)))
        dfs.append(int(counts[i].size - counts[i - 1].size))
    ss_e = float(np.sum((y - means[L][keys[L]]) ** 2))
    df_e = int(N - counts[L].size)
    if df_e < 1:
        raise ValueError("no replicate determinations within the innermost groups")
    for i, d in enumerate(dfs):
        if d < 1:
            raise ValueError(f"factor {names[i]!r} has only one level within each "
                             f"{'outer group' if i else 'data set'}")
    ms = [s / d for s, d in zip(ss, dfs)]
    ms_e = ss_e / df_e

    # sum over groups g at depth a of (sum over subgroups h of g at depth b of n_h^2) / n_g
    def q(a: int, b: int) -> float:
        nh = counts[b].astype(float)
        parent_of_h = np.zeros(nh.size, dtype=int)
        parent_of_h[keys[b]] = keys[a]
        acc = np.bincount(parent_of_h, weights=nh**2, minlength=counts[a].size)
        return float(np.sum(acc / counts[a]))

    # k[i][j]: coefficient of sigma_j^2 in E[MS_i], 1-based factor depths, j >= i.
    k = {(i, j): (q(i, j) - q(i - 1, j)) / dfs[i - 1]
         for i in range(1, L + 1) for j in range(i, L + 1)}

    # Linear combinations of (MS_1..MS_L, MS_e) for each variance estimate.
    n_ms = L + 1
    e_vec = np.zeros(n_ms)
    e_vec[L] = 1.0
    vecs: dict[int, np.ndarray] = {}
    estimates: dict[int, float] = {}
    raw: dict[int, float] = {}
    ms_vec = np.array(ms + [ms_e])
    for i in range(L, 0, -1):
        v = np.zeros(n_ms)
        v[i - 1] = 1.0
        v -= e_vec
        for j in range(i + 1, L + 1):
            v -= k[(i, j)] * vecs[j]
        v /= k[(i, i)]
        est = float(v @ ms_vec)
        raw[i] = est
        if est < 0:
            vecs[i] = np.zeros(n_ms)
            estimates[i] = 0.0
        else:
            vecs[i] = v
            estimates[i] = est

    components = []
    for i in range(1, L + 1):
        inner = f"between {names[i - 1]}"
        if i > 1:
            inner += " (within " + ", ".join(names[: i - 1]) + ")"
        components.append(Component(inner, raw[i], estimates[i], raw[i] < 0,
                                    float(dfs[i - 1])))
    components.append(Component("repeatability (within groups)", ms_e, ms_e, False,
                                float(df_e)))

    total_vec = e_vec + sum(vecs.values())
    ip_var = float(total_vec @ ms_vec)
    all_df = np.array(dfs + [df_e], dtype=float)
    denom = float(np.sum((total_vec * ms_vec) ** 2 / all_df))
    ip_df = ip_var**2 / denom if denom > 0 else float("nan")
    s_r = float(np.sqrt(ms_e))
    s_ip = float(np.sqrt(ip_var))

    rows = [{"source": c.name, "df": d, "SS": s, "MS": m}
            for c, d, s, m in zip(components[:-1], dfs, ss, ms)]
    rows.append({"source": "within (repeatability)", "df": df_e, "SS": ss_e, "MS": ms_e})
    anova = pd.DataFrame(rows)
    for i in range(1, L + 1):
        for j in range(1, L + 1):
            anova.loc[i - 1, f"k_{j}"] = k.get((i, j), 0.0)

    return IntermediatePrecisionResult(
        factors=names, n=int(N), mean=float(y.mean()), alpha=alpha, anova=anova,
        components=components, repeatability_sd=s_r, repeatability_df=df_e,
        repeatability_ci=sd_interval(s_r, df_e, alpha),
        ip_sd=s_ip, ip_df=float(ip_df), ip_ci=sd_interval(s_ip, ip_df, alpha),
    )
