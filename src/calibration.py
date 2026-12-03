"""Calibration and conformal correction, as used in the notebooks.

Forecast arrays follow the notebooks' layout:
    forecasts: (windows, horizon, 11 quantiles) at levels
               [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    actuals:   (windows, horizon)
The nominal 80% band is the 10th to 90th percentile (indices 1 and 9).
"""
from __future__ import annotations

import math

import numpy as np

LOWER, UPPER = 1, 9


def band(forecasts: np.ndarray, day: int) -> tuple[np.ndarray, np.ndarray]:
    return forecasts[:, day, LOWER], forecasts[:, day, UPPER]


def inside(y, lo, hi) -> np.ndarray:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return (y >= lo) & (y <= hi)


def coverage(y, lo, hi) -> float:
    return float(inside(y, lo, hi).mean())


def coverage_by_horizon(forecasts: np.ndarray, actuals: np.ndarray) -> np.ndarray:
    return np.array([coverage(actuals[:, d], *band(forecasts, d)) for d in range(actuals.shape[1])])


def coverage_by_regime(forecasts, actuals, regimes, day, labels=("low_vol", "high_vol")) -> dict:
    hit = inside(actuals[:, day], *band(forecasts, day))
    regimes = np.asarray(regimes)
    return {r: (float(hit[regimes == r].mean()), int((regimes == r).sum())) for r in labels}


def conformity_scores(lo, hi, y) -> np.ndarray:
    """How far each outcome fell outside its band; negative means inside."""
    lo, hi, y = map(np.asarray, (lo, hi, y))
    return np.maximum(lo - y, y - hi)


def chronological_split(n: int, cal_frac: float = 0.6) -> int:
    return int(cal_frac * n)


def split_conformal_quantile(scores, alpha: float = 0.2, finite_sample: bool = False) -> float:
    """Cushion added to both sides of every future band.

    finite_sample=False reproduces the notebooks: the plain (1 - alpha) quantile.
    finite_sample=True uses the ceil((n + 1)(1 - alpha)) / n level that the
    textbook split-conformal guarantee needs (Vovk et al.; Lei et al. 2018).
    """
    scores = np.asarray(scores, dtype=float)
    if not finite_sample:
        return float(np.quantile(scores, 1 - alpha))
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    return float(np.sort(scores)[k - 1])


def adaptive_conformal(cal_scores, test_lo, test_hi, test_y, alpha: float = 0.2,
                       gamma: float = 0.01, clip: tuple[float, float] = (0.01, 0.5)) -> dict:
    """Adaptive conformal inference (Gibbs & Candes 2021), exactly as in notebooks 04, 12 and 13.

    Each step uses the (1 - alpha_t) quantile of all scores seen so far, then moves
    alpha_t by gamma * (alpha - miss) and adds the new score to the history.
    """
    history = list(np.asarray(cal_scores, dtype=float))
    a_t = alpha
    covered, widths, alphas = [], [], []
    for lo, hi, y in zip(test_lo, test_hi, test_y):
        a_t = float(np.clip(a_t, *clip))
        q_t = np.quantile(history, 1 - a_t)
        L, H = lo - q_t, hi + q_t
        ok = bool(L <= y <= H)
        covered.append(ok)
        widths.append(H - L)
        alphas.append(a_t)
        a_t = a_t + gamma * (alpha - (0 if ok else 1))
        history.append(max(lo - y, y - hi))
    return {"covered": np.array(covered), "widths": np.array(widths), "alphas": np.array(alphas)}
