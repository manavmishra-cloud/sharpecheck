"""Sharpe ratio estimation and the sample moments the deflation formulas need."""

from __future__ import annotations

import numpy as np

__all__ = ["sharpe_ratio", "annualise", "deannualise", "sample_moments"]


def sharpe_ratio(returns, risk_free: float = 0.0, ddof: int = 1) -> float:
    """Per-period Sharpe ratio of a return series.

    Deliberately *not* annualised. Every formula in this package operates on
    per-period Sharpe ratios, because annualising before deflating is one of the
    easiest ways to get a wrong answer: the sqrt(periods) factor does not pass
    cleanly through the skewness and kurtosis terms of the PSR.

    Parameters
    ----------
    returns : array-like
        Non-cumulative per-period returns.
    risk_free : float
        Per-period risk-free rate, in the same units as ``returns``.
    ddof : int
        Delta degrees of freedom for the standard deviation. Defaults to 1
        (sample standard deviation).
    """
    r = np.asarray(returns, dtype=float).ravel()
    r = r[np.isfinite(r)]
    if r.size < 2:
        raise ValueError("need at least 2 finite observations")
    sd = r.std(ddof=ddof)
    if sd == 0:
        raise ValueError("return series has zero variance; Sharpe is undefined")
    return float((r.mean() - risk_free) / sd)


def annualise(sr: float, periods_per_year: int) -> float:
    """Scale a per-period Sharpe ratio to annual units."""
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return float(sr * np.sqrt(periods_per_year))


def deannualise(sr_annual: float, periods_per_year: int) -> float:
    """Scale an annual Sharpe ratio back to per-period units."""
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return float(sr_annual / np.sqrt(periods_per_year))


def sample_moments(returns) -> tuple[int, float, float]:
    """Return ``(n, skewness, kurtosis)`` for a return series.

    Kurtosis is the **non-excess** fourth standardised moment, so a Gaussian
    series gives 3.0, not 0.0. The PSR formula of Bailey & Lopez de Prado (2012)
    is written in terms of non-excess kurtosis; passing excess kurtosis is a
    common and silent error, so this function fixes the convention in one place.
    """
    r = np.asarray(returns, dtype=float).ravel()
    r = r[np.isfinite(r)]
    n = r.size
    if n < 2:
        raise ValueError("need at least 2 finite observations")
    sd = r.std(ddof=0)
    if sd == 0:
        raise ValueError("return series has zero variance")
    z = (r - r.mean()) / sd
    return n, float((z**3).mean()), float((z**4).mean())
