"""Minimum backtest length: how much data a claimed Sharpe ratio needs to mean anything.

Reference
---------
Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2014).
"Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest
Overfitting on Out-of-Sample Performance." *Notices of the AMS* 61(5), 458-471.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .dsr import EULER_MASCHERONI

__all__ = [
    "minimum_backtest_length",
    "minimum_backtest_length_approx",
    "expected_max_sharpe_z",
]


def expected_max_sharpe_z(n_trials: int) -> float:
    """Expected maximum of ``n_trials`` standard normal draws (Gumbel approximation)."""
    if n_trials < 2:
        raise ValueError("n_trials must be >= 2")
    g = EULER_MASCHERONI
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float((1.0 - g) * z1 + g * z2)


def minimum_backtest_length(n_trials: int, target_annual_sr: float) -> float:
    """Years of data needed before a claimed annual Sharpe stops being explicable by chance.

    Read it as a floor, not a target: with fewer years than this, an annualised
    Sharpe ratio of ``target_annual_sr`` is what you would *expect* to see from
    ``n_trials`` worthless strategies, so observing it tells you nothing.

    The result is often uncomfortable. Two years of daily data and a few hundred
    parameter sweeps will manufacture a Sharpe ratio of 1 with no signal present.
    """
    if target_annual_sr <= 0:
        raise ValueError("target_annual_sr must be positive")
    return float((expected_max_sharpe_z(n_trials) / target_annual_sr) ** 2)


def minimum_backtest_length_approx(n_trials: int, target_annual_sr: float) -> float:
    """Closed-form ``2*ln(N) / SR^2`` approximation to :func:`minimum_backtest_length`.

    Accurate enough for mental arithmetic and useful as a sanity check on the
    exact form. Kept separate rather than substituted, because the approximation
    drifts for small ``n_trials``.
    """
    if n_trials < 2:
        raise ValueError("n_trials must be >= 2")
    if target_annual_sr <= 0:
        raise ValueError("target_annual_sr must be positive")
    return float(2.0 * np.log(n_trials) / target_annual_sr**2)
