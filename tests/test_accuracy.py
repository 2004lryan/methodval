"""Accuracy: recovery and bias intervals against scipy.stats and statsmodels."""

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.weightstats import DescrStatsW

from methodval import recovery

NOMINAL = np.repeat([80.0, 100.0, 120.0], 3)
MEASURED = np.array([79.1, 80.6, 79.8, 99.2, 100.9, 100.3, 118.7, 121.0, 119.6])


def test_overall_recovery_interval():
    res = recovery(NOMINAL, MEASURED, alpha=0.05)
    r = 100 * MEASURED / NOMINAL
    lo, hi = stats.t.interval(0.95, r.size - 1, loc=r.mean(), scale=stats.sem(r))
    assert res.mean_recovery == pytest.approx(r.mean())
    assert res.sd_recovery == pytest.approx(r.std(ddof=1))
    assert res.recovery_ci == pytest.approx((lo, hi))
    assert res.mean_bias_pct == pytest.approx(r.mean() - 100)


@pytest.mark.parametrize("alpha", [0.05, 0.10])
def test_per_level_against_statsmodels(alpha):
    res = recovery(NOMINAL, MEASURED, alpha=alpha)
    for _, row in res.table.iterrows():
        m = NOMINAL == row["level"]
        r = 100 * MEASURED[m] / NOMINAL[m]
        d = DescrStatsW(r)
        lo, hi = d.tconfint_mean(alpha=alpha)
        assert row["mean_recovery_pct"] == pytest.approx(r.mean())
        assert (row["recovery_ci_low"], row["recovery_ci_high"]) == pytest.approx((lo, hi))
        b = DescrStatsW(MEASURED[m] - NOMINAL[m])
        assert (row["bias_ci_low"], row["bias_ci_high"]) == pytest.approx(
            b.tconfint_mean(alpha=alpha))
        assert row["mean_bias"] == pytest.approx((MEASURED[m] - NOMINAL[m]).mean())


def test_level_labels():
    res = recovery(NOMINAL, MEASURED, level=["low"] * 3 + ["mid"] * 3 + ["high"] * 3)
    assert set(res.table["level"]) == {"low", "mid", "high"}


def test_errors():
    with pytest.raises(ValueError):
        recovery([0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        recovery([1.0, 2.0], [1.0])
