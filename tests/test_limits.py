"""Detection and quantitation limits, checked by independent computation with numpy/statsmodels.

No published worked example with retrievable numbers was used for these formulas; the
expected values are recomputed here from the definitions in ICH Q2(R2) 3.2.3.2 and 3.2.3.3.
"""

import numpy as np
import pytest
import statsmodels.api as sm

from methodval import fit_linearity, limits

LOW_X = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
LOW_Y = np.array([262.0, 498.0, 1015.0, 1489.0, 2030.0, 2502.0])
BLANKS = np.array([3.1, -2.4, 4.0, 0.8, -1.7, 2.2, -0.5, 1.9, -3.0, 0.6])


def test_blank_method():
    res = limits.from_blank(BLANKS, slope=5000.0)
    sigma = np.std(BLANKS, ddof=1)
    assert res.sigma == pytest.approx(sigma)
    assert res.dl == pytest.approx(3.3 * sigma / 5000.0)
    assert res.ql == pytest.approx(10 * sigma / 5000.0)
    assert "3.2.3.3" in res.source


def test_negative_slope_uses_magnitude():
    res = limits.from_blank(BLANKS, slope=-5000.0)
    assert res.dl > 0


def test_residual_sd_method():
    fit = fit_linearity(LOW_X, LOW_Y)
    res = limits.from_residual_sd(fit)
    model = sm.OLS(LOW_Y, sm.add_constant(LOW_X)).fit()
    sigma = np.sqrt(model.ssr / (LOW_X.size - 2))
    assert res.sigma == pytest.approx(sigma, rel=1e-10)
    assert res.dl == pytest.approx(3.3 * sigma / model.params[1], rel=1e-10)
    assert res.ql == pytest.approx(10 * sigma / model.params[1], rel=1e-10)


def test_residual_sd_rejects_weighted_fit():
    with pytest.raises(ValueError):
        limits.from_residual_sd(fit_linearity(LOW_X, LOW_Y, weighting="1/x"))


def test_intercept_sd_method():
    curves = np.repeat([1, 2, 3], LOW_X.size)
    x = np.tile(LOW_X, 3)
    y = np.concatenate([LOW_Y, LOW_Y * 1.01 + 6.0, LOW_Y * 0.99 - 4.0])
    res = limits.from_intercepts(x, y, curves)
    fits = [sm.OLS(y[curves == c], sm.add_constant(x[curves == c])).fit() for c in (1, 2, 3)]
    intercepts = np.array([f.params[0] for f in fits])
    slopes = np.array([f.params[1] for f in fits])
    sigma = np.std(intercepts, ddof=1)
    assert res.sigma == pytest.approx(sigma, rel=1e-9)
    assert res.slope == pytest.approx(slopes.mean(), rel=1e-12)
    assert res.dl == pytest.approx(3.3 * sigma / slopes.mean(), rel=1e-9)
    assert res.ql == pytest.approx(10 * sigma / slopes.mean(), rel=1e-9)


def test_intercept_se_is_labelled_as_substitute():
    fit = fit_linearity(LOW_X, LOW_Y)
    res = limits.from_intercept_se(fit)
    model = sm.OLS(LOW_Y, sm.add_constant(LOW_X)).fit()
    assert res.sigma == pytest.approx(model.bse[0], rel=1e-10)
    assert "substitute" in res.note


def test_signal_to_noise():
    c = np.array([0.01, 0.01, 0.02, 0.02, 0.05, 0.05])
    signal = np.array([2.0, 2.4, 4.4, 4.0, 10.5, 9.9])
    noise = np.full(6, 0.8)
    res = limits.from_signal_to_noise(c, signal, noise)
    sn = signal / noise
    mean_sn = {0.01: sn[:2].mean(), 0.02: sn[2:4].mean(), 0.05: sn[4:].mean()}
    # Primary: lowest tested level reaching the ratio (0.02 reaches 5.25; 0.05 reaches 12.75).
    assert res.dl == 0.02
    assert res.ql == 0.05
    # Secondary: S/N closest to 3 (log scale) is the 0.01 level (2.75); closest to 10 is 0.05.
    assert res.dl_extrapolated == pytest.approx(0.01 * 3 / mean_sn[0.01])
    assert res.ql_extrapolated == pytest.approx(0.05 * 10 / mean_sn[0.05])
    assert "3.2.3.2" in res.source
    rows = {q.name: q for q in res.quantities()}
    assert rows["DL (signal-to-noise)"].source.startswith("ICH Q2(R2) 3.2.3.2")
    assert rows["DL, extrapolated from S/N (secondary)"].source.startswith("General statistics")


def test_signal_to_noise_ratio_not_reached():
    res = limits.from_signal_to_noise([0.01, 0.02], [1.5, 4.0], [1.0, 1.0])
    assert res.dl == 0.02 and np.isnan(res.ql)
    ql_row = next(q for q in res.quantities() if q.name == "QL (signal-to-noise)")
    assert ql_row.value is None and "No tested concentration reached S/N 10" in ql_row.note


def test_errors():
    with pytest.raises(ValueError):
        limits.from_blank([1.0], 2.0)
    with pytest.raises(ValueError):
        limits.from_blank([1.0, 2.0], 0.0)
    with pytest.raises(ValueError):
        limits.from_intercepts(LOW_X, LOW_Y, np.ones(LOW_X.size))
    with pytest.raises(ValueError):
        limits.from_signal_to_noise([0.1], [1.0], [0.0])
