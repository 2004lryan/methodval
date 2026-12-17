"""Linear response: cross-checks against statsmodels and scipy, and NIST published values."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.anova import anova_lm

from methodval import fit_linearity

DATA = Path(__file__).parent / "data"

# Calibration data with three replicates at five levels (illustrative values).
X = np.repeat([50.0, 75.0, 100.0, 125.0, 150.0], 3)
Y = np.array([512.1, 508.7, 515.3, 760.2, 765.9, 757.4, 1013.8, 1009.5, 1020.4,
              1262.0, 1270.3, 1258.1, 1519.6, 1507.2, 1525.8])


@pytest.mark.parametrize("weighting,w", [("1", None), ("1/x", 1 / X), ("1/x2", 1 / X**2)])
def test_matches_statsmodels(weighting, w):
    res = fit_linearity(X, Y, weighting=weighting, alpha=0.05)
    design = sm.add_constant(X)
    if w is None:
        model = sm.OLS(Y, design).fit()
    else:
        model = sm.WLS(Y, design, weights=w / w.mean()).fit()
    b0, b1 = model.params
    assert res.intercept == pytest.approx(b0, rel=1e-10)
    assert res.slope == pytest.approx(b1, rel=1e-10)
    assert res.se_intercept == pytest.approx(model.bse[0], rel=1e-9)
    assert res.se_slope == pytest.approx(model.bse[1], rel=1e-9)
    ci = model.conf_int(alpha=0.05)
    assert res.intercept_ci == pytest.approx(tuple(ci[0]), rel=1e-9)
    assert res.slope_ci == pytest.approx(tuple(ci[1]), rel=1e-9)
    assert res.r_squared == pytest.approx(model.rsquared, rel=1e-10)
    assert res.residual_sd == pytest.approx(np.sqrt(model.scale), rel=1e-10)
    np.testing.assert_allclose(res.residuals, model.resid, rtol=1e-9, atol=1e-9)


def test_unweighted_r_matches_pearson():
    res = fit_linearity(X, Y)
    lr = stats.linregress(X, Y)
    assert res.r == pytest.approx(lr.rvalue, rel=1e-12)
    assert res.slope == pytest.approx(lr.slope, rel=1e-12)
    assert res.se_intercept == pytest.approx(lr.intercept_stderr, rel=1e-10)


@pytest.mark.parametrize("weighting", ["1", "1/x", "1/x2"])
def test_lack_of_fit_matches_nested_model_f_test(weighting):
    """Lack of fit = straight line against the one-mean-per-level model."""
    res = fit_linearity(X, Y, weighting=weighting)
    w = {"1": np.ones_like(X), "1/x": 1 / X, "1/x2": 1 / X**2}[weighting]
    df = pd.DataFrame({"x": X, "y": Y})
    line = sm.WLS.from_formula("y ~ x", df, weights=w).fit()
    cells = sm.WLS.from_formula("y ~ C(x)", df, weights=w).fit()
    table = anova_lm(line, cells)
    assert res.lack_of_fit.f == pytest.approx(table["F"].iloc[1], rel=1e-8)
    assert res.lack_of_fit.p_value == pytest.approx(table["Pr(>F)"].iloc[1], rel=1e-7)
    assert res.lack_of_fit.df_lack_of_fit == 3
    assert res.lack_of_fit.df_pure_error == 10


def test_no_replicates_no_lack_of_fit():
    res = fit_linearity([1, 2, 3, 4, 5], [2.1, 3.9, 6.2, 7.8, 10.1])
    assert res.lack_of_fit is None
    assert "replicate" in res.lack_of_fit_reason


def test_back_calculated():
    res = fit_linearity(X, Y)
    bc = res.back_calculated()
    x_hat = (Y - res.intercept) / res.slope
    expected = pd.Series(x_hat).groupby(X).mean()
    np.testing.assert_allclose(bc["mean_back_calculated"], expected.values, rtol=1e-12)
    np.testing.assert_allclose(bc["relative_error_pct"],
                               100 * (expected.values - expected.index) / expected.index)


def test_nist_norris_certified_values():
    """NIST StRD linear regression dataset Norris (calibration of ozone monitors).

    Certified values from https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Norris.dat
    """
    d = pd.read_csv(DATA / "nist_norris.csv")
    res = fit_linearity(d["x"], d["y"])
    assert res.intercept == pytest.approx(-0.262323073774029, rel=1e-9)
    assert res.slope == pytest.approx(1.00211681802045, rel=1e-12)
    assert res.se_intercept == pytest.approx(0.232818234301152, rel=1e-9)
    assert res.se_slope == pytest.approx(0.429796848199937e-03, rel=1e-9)
    assert res.residual_sd == pytest.approx(0.884796396144373, rel=1e-9)
    assert res.r_squared == pytest.approx(0.999993745883712, rel=1e-12)


def test_nist_load_cell_lack_of_fit():
    """NIST/SEMATECH e-Handbook of Statistical Methods, section 4.6.1 (load cell calibration).

    Straight-line fit of deflection on load, 20 loads x 2 replicates (the NIST StRD Pontius
    data). Published results, section 4.6.1.5
    (https://www.itl.nist.gov/div898/handbook/pmd/section6/pmd615.htm):
    B0 = 0.614969E-02 (SD 0.7132E-03), B1 = 0.722103E-06 (SD 0.3969E-09),
    residual SD = 0.0021712694 on 38 df, lack-of-fit F = 214.7464, critical F(0.05; 18, 20) = 2.15.
    The residual SD (0.00217127) and F (214.7469) computed here agree with the published
    values to about 2e-6 relative (they differ from the published output in the seventh
    significant digit), so the tolerances are 1e-5.
    """
    d = pd.read_csv(DATA / "nist_pontius.csv")
    res = fit_linearity(d["x"], d["y"])
    assert res.intercept == pytest.approx(0.614969e-02, rel=1e-5)
    assert res.se_intercept == pytest.approx(0.7132e-03, rel=1e-3)
    assert res.slope == pytest.approx(0.722103e-06, rel=1e-6)
    assert res.se_slope == pytest.approx(0.3969e-09, rel=1e-3)
    assert res.residual_sd == pytest.approx(0.0021712694, rel=1e-5)
    assert res.df == 38
    lof = res.lack_of_fit
    assert (lof.df_lack_of_fit, lof.df_pure_error) == (18, 20)
    assert lof.f == pytest.approx(214.7464, rel=1e-5)
    assert stats.f.ppf(0.95, 18, 20) == pytest.approx(2.15, abs=0.005)


def test_input_errors():
    with pytest.raises(ValueError):
        fit_linearity([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        fit_linearity([0, 1, 2], [0, 1, 2], weighting="1/x")
    with pytest.raises(ValueError):
        fit_linearity([1, 2, 3], [1, 2, 3], weighting="1/y")
    with pytest.raises(ValueError):
        fit_linearity([1, 1, 1], [1, 2, 3])
