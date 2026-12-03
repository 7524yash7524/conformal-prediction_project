"""Two kinds of tests.

1. Reproduction: the saved Chronos-2 forecasts in data/ give exactly the numbers
   reported in the README and the SSRN paper.
2. Behaviour: on synthetic data, the conformal functions do what the theory says.
   These need no model download, so CI runs in seconds.
"""
from pathlib import Path

import numpy as np
import pytest

from src.calibration import (adaptive_conformal, band, chronological_split, conformity_scores, coverage,
                             coverage_by_horizon, coverage_by_regime, split_conformal_quantile)

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def sensex():
    return (np.load(DATA / "forecasts.npy"), np.load(DATA / "actuals.npy"), np.load(DATA / "sensex_regime_labels.npy"))


@pytest.fixture(scope="module")
def nifty():
    return (np.load(DATA / "nifty_forecasts.npy"), np.load(DATA / "nifty_actuals.npy"), np.load(DATA / "nifty_regime_labels.npy"))


# ---------- 1. reproduce the published numbers ----------

def pct(x):
    return round(100 * x, 1)


def test_shapes(sensex, nifty):
    assert sensex[0].shape == (352, 30, 11) and sensex[1].shape == (352, 30)
    assert nifty[0].shape == (403, 30, 11) and nifty[1].shape == (403, 30)


@pytest.mark.parametrize("which,expected", [
    ("sensex", [80.7, 73.6, 74.1, 74.4]),
    ("nifty", [80.6, 75.4, 70.7, 75.4]),
])
def test_coverage_by_horizon_matches_readme(which, expected, sensex, nifty):
    f, y, _ = sensex if which == "sensex" else nifty
    cov = coverage_by_horizon(f, y)
    assert [pct(cov[d]) for d in (0, 1, 15, 29)] == expected


def test_regime_reversal_matches_readme(sensex, nifty):
    f, y, r = sensex
    assert {k: (pct(v[0]), v[1]) for k, v in coverage_by_regime(f, y, r, 0).items()} == {"low_vol": (83.8, 197), "high_vol": (76.8, 155)}
    assert {k: pct(v[0]) for k, v in coverage_by_regime(f, y, r, 29).items()} == {"low_vol": 70.1, "high_vol": 80.0}
    f, y, r = nifty
    assert {k: pct(v[0]) for k, v in coverage_by_regime(f, y, r, 0).items()} == {"low_vol": 85.7, "high_vol": 74.4}
    assert {k: pct(v[0]) for k, v in coverage_by_regime(f, y, r, 29).items()} == {"low_vol": 71.7, "high_vol": 80.0}


def test_conformal_correction_matches_readme(sensex):
    f, y, _ = sensex
    lo, hi = band(f, 15)
    yy = y[:, 15]
    c = chronological_split(len(yy))
    assert len(yy) - c == 141
    scores = conformity_scores(lo[:c], hi[:c], yy[:c])
    q = split_conformal_quantile(scores, 0.2)
    tl, th, ty = lo[c:], hi[c:], yy[c:]
    assert pct(coverage(ty, tl, th)) == 75.2
    assert pct(coverage(ty, tl - q, th + q)) == 78.0
    assert round(np.mean(th - tl)) == 5152
    assert round(np.mean(th - tl + 2 * q)) == 5387
    aci = adaptive_conformal(scores, tl, th, ty, alpha=0.2, gamma=0.01)
    assert pct(aci["covered"].mean()) == 78.7
    assert round(aci["widths"].mean()) == 5630


# ---------- 2. behaviour on synthetic data ----------

def test_scores_are_negative_inside_and_positive_outside():
    s = conformity_scores(lo=[0, 0, 0], hi=[1, 1, 1], y=[0.5, 1.5, -2])
    assert s.tolist() == [-0.5, 0.5, 2.0]


def test_split_conformal_reaches_target_on_exchangeable_data():
    rng = np.random.default_rng(1)
    z = 1.2816 * 0.7  # model's band is too narrow: covers about 63%
    covs = []
    for _ in range(400):
        cal = rng.standard_normal(200)
        q = split_conformal_quantile(np.abs(cal) - z, 0.2, finite_sample=True)
        test = rng.standard_normal(2000)
        covs.append(np.mean(np.abs(test) <= z + q))
    m = np.mean(covs)
    assert 0.795 <= m <= 0.8 + 1 / 201 + 0.005


def test_finite_sample_correction_is_slightly_wider():
    s = np.random.default_rng(2).standard_normal(211)
    assert split_conformal_quantile(s, 0.2, finite_sample=True) >= split_conformal_quantile(s, 0.2)
    assert split_conformal_quantile(np.zeros(3), 0.2, finite_sample=True) == np.inf


def test_aci_recovers_coverage_after_a_volatility_jump():
    rng = np.random.default_rng(3)
    n = 4000
    sd = np.r_[np.ones(n // 2), 2.5 * np.ones(n // 2)]
    y = rng.standard_normal(n) * sd
    lo, hi = -1.2816 * np.ones(n), 1.2816 * np.ones(n)
    cal = conformity_scores(lo[:200], hi[:200], y[:200])
    out = adaptive_conformal(cal, lo[200:], hi[200:], y[200:], alpha=0.2, gamma=0.01)
    late = out["covered"][-1000:].mean()
    fixed_q = split_conformal_quantile(cal, 0.2)
    fixed_late = coverage(y[-1000:], lo[-1000:] - fixed_q, hi[-1000:] + fixed_q)
    assert abs(late - 0.8) < 0.04
    assert fixed_late < 0.6
    assert out["alphas"].min() >= 0.01 and out["alphas"].max() <= 0.5
