"""Precision: repeatability and variance components.

Cross-checks: NIST StRD one-way ANOVA dataset SiRstv (certified values), statsmodels
ANOVA tables and REML mixed models, and closed-form expected-mean-square formulas
written out independently below.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

from methodval import intermediate_precision, repeatability
from methodval.precision import sd_interval

DATA = Path(__file__).parent / "data"


def test_repeatability():
    y = np.array([99.8, 100.4, 100.1, 99.6, 100.9, 100.2])
    res = repeatability(y, alpha=0.05)
    s = y.std(ddof=1)
    assert res.sd == pytest.approx(s)
    assert res.rsd == pytest.approx(100 * s / y.mean())
    lo = s * np.sqrt(5 / stats.chi2.ppf(0.975, 5))
    hi = s * np.sqrt(5 / stats.chi2.ppf(0.025, 5))
    assert res.sd_ci == pytest.approx((lo, hi))
    assert res.rsd_ci == pytest.approx((100 * lo / y.mean(), 100 * hi / y.mean()))


def test_sd_interval_contains_estimate():
    lo, hi = sd_interval(1.0, 10, 0.05)
    assert lo < 1.0 < hi


def test_nist_sirstv_certified_anova():
    """NIST StRD ANOVA dataset SiRstv: 5 instruments x 5 replicates.

    Certified values from https://www.itl.nist.gov/div898/strd/anova/SiRstv.dat
    """
    d = pd.read_csv(DATA / "nist_sirstv.csv")
    res = intermediate_precision(d["resistance"], [d["instrument"]], names=["instrument"])
    a = res.anova
    assert a.loc[0, "df"] == 4 and a.loc[1, "df"] == 20
    assert a.loc[0, "SS"] == pytest.approx(5.11462616000000e-02, rel=1e-9)
    assert a.loc[0, "MS"] == pytest.approx(1.27865654000000e-02, rel=1e-9)
    assert a.loc[1, "SS"] == pytest.approx(2.16636560000000e-01, rel=1e-9)
    assert a.loc[1, "MS"] == pytest.approx(1.08318280000000e-02, rel=1e-9)
    assert a.loc[0, "MS"] / a.loc[1, "MS"] == pytest.approx(1.18046237440255, rel=1e-9)
    assert res.repeatability_sd == pytest.approx(1.04076068334656e-01, rel=1e-9)
    between = res.components[0]
    assert between.variance == pytest.approx((1.27865654e-02 - 1.0831828e-02) / 5, rel=1e-8)
    assert not between.truncated


def _oneway_reference(y, g):
    """Closed-form one-way random-effects estimates (unbalanced n0 coefficient)."""
    df = pd.DataFrame({"y": y, "g": g})
    sizes = df.groupby("g")["y"].size().to_numpy()
    a, n = sizes.size, sizes.sum()
    grand = df["y"].mean()
    means = df.groupby("g")["y"].mean()
    ss_b = float(np.sum(sizes * (means.to_numpy() - grand) ** 2))
    ss_w = float(((df["y"] - df["g"].map(means)) ** 2).sum())
    ms_b, ms_w = ss_b / (a - 1), ss_w / (n - a)
    n0 = (n - np.sum(sizes**2) / n) / (a - 1)
    s2_b = max(0.0, (ms_b - ms_w) / n0)
    return ms_b, ms_w, n0, s2_b, a - 1, n - a


@pytest.mark.parametrize("sizes", [(3, 3, 3, 3), (2, 4, 3, 5, 2)])
def test_oneway_against_closed_form_and_statsmodels(sizes):
    rng = np.random.default_rng(7)
    g = np.repeat(np.arange(len(sizes)), sizes)
    y = 100 + rng.normal(0, 1.0, len(sizes))[g] + rng.normal(0, 0.5, g.size)
    res = intermediate_precision(y, [g], names=["day"])
    ms_b, ms_w, n0, s2_b, df_b, df_w = _oneway_reference(y, g)
    assert res.anova.loc[0, "MS"] == pytest.approx(ms_b)
    assert res.anova.loc[1, "MS"] == pytest.approx(ms_w)
    assert res.anova.loc[0, "k_1"] == pytest.approx(n0)
    assert res.components[0].variance == pytest.approx(s2_b)
    assert res.ip_sd == pytest.approx(np.sqrt(s2_b + ms_w))
    assert res.rsd_ip == pytest.approx(100 * np.sqrt(s2_b + ms_w) / y.mean())
    # Satterthwaite df for s_IP^2 = MS_b / n0 + (1 - 1/n0) MS_w
    c_b, c_w = 1 / n0, 1 - 1 / n0
    nu = (c_b * ms_b + c_w * ms_w) ** 2 / ((c_b * ms_b) ** 2 / df_b + (c_w * ms_w) ** 2 / df_w)
    assert res.ip_df == pytest.approx(nu)
    assert res.ip_ci == pytest.approx(sd_interval(res.ip_sd, nu, 0.05))

    table = anova_lm(ols("y ~ C(g)", pd.DataFrame({"y": y, "g": g})).fit())
    assert res.anova.loc[0, "SS"] == pytest.approx(table["sum_sq"].iloc[0])
    assert res.anova.loc[1, "SS"] == pytest.approx(table["sum_sq"].iloc[1])


def test_negative_component_truncated_to_zero():
    # Day means nearly identical, large within-day scatter: MS_between < MS_within.
    y = np.array([99.0, 101.0, 100.0, 101.2, 98.9, 100.1, 100.9, 99.1, 100.05])
    g = np.repeat([1, 2, 3], 3)
    res = intermediate_precision(y, [g], names=["day"])
    comp = res.components[0]
    assert comp.variance_estimate < 0
    assert comp.variance == 0.0 and comp.truncated
    assert res.ip_sd == pytest.approx(res.repeatability_sd)
    assert res.ip_df == pytest.approx(res.repeatability_df)
    note = next(q.note for q in res.quantities() if q.name.startswith("Variance component, between"))
    assert "set to 0" in note


def _nested_data(n_a, n_b, n_r, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for a in range(n_a):
        ea = rng.normal(0, 0.8)
        for b in range(n_b):
            eb = rng.normal(0, 0.6)
            for _ in range(n_r):
                rows.append({"analyst": f"A{a}", "day": f"d{b}",
                             "y": 100 + ea + eb + rng.normal(0, 0.3)})
    return pd.DataFrame(rows)


def test_balanced_nested_against_statsmodels_anova_and_reml():
    d = _nested_data(4, 3, 3)
    res = intermediate_precision(d["y"], d[["analyst", "day"]])
    table = anova_lm(ols("y ~ C(analyst) + C(analyst):C(day)", d).fit())
    np.testing.assert_allclose(res.anova["SS"], table["sum_sq"].to_numpy(), rtol=1e-9)
    np.testing.assert_allclose(res.anova["df"], table["df"].to_numpy())
    assert not res.any_truncated

    # For balanced data REML estimates equal the ANOVA estimates when all are positive.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sm.MixedLM.from_formula("y ~ 1", groups="analyst", re_formula="1",
                                    vc_formula={"day": "0 + C(day)"}, data=d)
        fit = m.fit(reml=True, method="lbfgs")
    s2_a, s2_b = res.components[0].variance, res.components[1].variance
    assert s2_a == pytest.approx(float(fit.cov_re.iloc[0, 0]), rel=1e-3)
    assert s2_b == pytest.approx(float(fit.vcomp[0]), rel=1e-3)
    assert res.repeatability_sd**2 == pytest.approx(fit.scale, rel=1e-3)


def test_unbalanced_nested_against_closed_form():
    d = _nested_data(3, 3, 3, seed=11)
    # Make it unbalanced: drop some replicates and one whole day.
    d = d.drop(index=[0, 1, 5, 13, 14, 15, 16, 17, 25]).reset_index(drop=True)
    res = intermediate_precision(d["y"], d[["analyst", "day"]])

    # Sequential sums of squares from residual sums of squares of nested OLS models.
    # (anova_lm on the rank-deficient interaction design does not give the nested SS here.)
    d["cell"] = d["analyst"] + "/" + d["day"]
    ssr = {f: ols(f"y ~ {f}", d).fit().ssr for f in ("1", "C(analyst)", "C(cell)")}
    expected_ss = [ssr["1"] - ssr["C(analyst)"], ssr["C(analyst)"] - ssr["C(cell)"],
                   ssr["C(cell)"]]
    np.testing.assert_allclose(res.anova["SS"], expected_ss, rtol=1e-9)
    ms_a, ms_b, ms_e = res.anova["SS"].to_numpy() / np.array([2, 5, 10])
    np.testing.assert_allclose(res.anova["df"], [2, 5, 10])

    # Expected mean square coefficients for the two-stage nested design, written out directly.
    n_ij = d.groupby(["analyst", "day"]).size()
    n_i = d.groupby("analyst").size()
    N, a, B = len(d), n_i.size, n_ij.size
    sum_ij2_over_ni = sum((n_ij[i] ** 2).sum() / n_i[i] for i in n_i.index)
    c1 = (N - sum_ij2_over_ni) / (B - a)
    c2 = (sum_ij2_over_ni - (n_ij**2).sum() / N) / (a - 1)
    c3 = (N - (n_i**2).sum() / N) / (a - 1)
    s2_b = max(0.0, (ms_b - ms_e) / c1)
    s2_a = max(0.0, (ms_a - ms_e - c2 * s2_b) / c3)
    assert res.anova.loc[1, "k_2"] == pytest.approx(c1)
    assert res.anova.loc[0, "k_2"] == pytest.approx(c2)
    assert res.anova.loc[0, "k_1"] == pytest.approx(c3)
    assert res.components[1].variance == pytest.approx(s2_b)
    assert res.components[0].variance == pytest.approx(s2_a)
    assert res.ip_sd == pytest.approx(np.sqrt(s2_a + s2_b + ms_e))


def test_inner_labels_reused_across_outer_groups():
    """Day labels d0, d1, ... repeat for each analyst but are different days."""
    d = _nested_data(2, 2, 2)
    res = intermediate_precision(d["y"], d[["analyst", "day"]])
    assert res.anova.loc[1, "df"] == 2  # 4 analyst-day groups - 2 analysts


def test_errors():
    with pytest.raises(ValueError):
        intermediate_precision([1.0, 2.0, 3.0], [[1, 2, 3]])  # no replicates
    with pytest.raises(ValueError):
        intermediate_precision([1.0, 2.0], [])
    with pytest.raises(ValueError):
        repeatability([1.0])
