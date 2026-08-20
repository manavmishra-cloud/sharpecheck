"""Deflated Sharpe Ratio: what the best of N trials looks like under a null of no skill.

Reference
---------
Bailey, D. H. and Lopez de Prado, M. (2014). "The Deflated Sharpe Ratio:
Correcting for Selection Bias, Backtest Overfitting and Non-Normality."
*Journal of Portfolio Management* 40(5), 94-107.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .psr import psr_from_moments
from .sharpe import sample_moments, sharpe_ratio

__all__ = ["EULER_MASCHERONI", "expected_max_sharpe", "deflated_sharpe_ratio", "deflate"]

#: Euler-Mascheroni constant, from the Gumbel limit of the maximum of N draws.
EULER_MASCHERONI = 0.5772156649015329


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum Sharpe ratio across ``n_trials`` strategies with **no skill**.

    This is the number that makes the whole package worth having. If you test
    1000 strategies that are all pure noise, the best one does not have a Sharpe
    ratio near zero -- it has a Sharpe ratio near this value, purely from the
    order statistics of the maximum. Comparing your winner against 0 instead of
    against this is the single most common error in backtest reporting.

    Uses the Gumbel approximation to the expected maximum of ``n_trials``
    independent standard normal draws, scaled by the observed dispersion of
    Sharpe ratios across the trials.

    Parameters
    ----------
    n_trials : int
        Number of independent strategy configurations tested. This means
        *every* variant you tried, including the ones you discarded early --
        not the number you chose to report.
    sr_variance : float
        Variance of the per-period Sharpe ratios **across** the trials. Note
        this is the cross-sectional dispersion of the trial Sharpes, not the
        sampling variance of any single Sharpe estimate.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if sr_variance < 0:
        raise ValueError("sr_variance must be non-negative")
    if n_trials == 1:
        return 0.0
    g = EULER_MASCHERONI
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    return float(np.sqrt(sr_variance) * ((1.0 - g) * z1 + g * z2))


def deflated_sharpe_ratio(
    observed_sr: float,
    sr_variance: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """Probability the selected strategy's true Sharpe ratio is positive.

    The DSR is the PSR evaluated against the *selection-adjusted* benchmark
    :func:`expected_max_sharpe`, rather than against zero. It simultaneously
    corrects for three things a raw Sharpe ratio ignores: how many strategies
    were tried, how long the track record is, and how non-normal the returns are.

    All Sharpe ratios are per-period; ``kurtosis`` is non-excess (Gaussian = 3).

    Returns
    -------
    float
        A probability. Convention: below 0.95 means the track record does not
        clear the bar set by its own selection process.
    """
    sr0 = expected_max_sharpe(n_trials, sr_variance)
    return psr_from_moments(observed_sr, sr0, n_obs, skew, kurtosis)


def deflate(trial_returns, selected: int | None = None) -> dict:
    """Deflate the best strategy in a trials matrix, inferring every input from the data.

    This is the convenience entry point: hand it everything you tested and it
    works out the trial count, the cross-sectional Sharpe dispersion and the
    selected strategy's moments for you.

    Parameters
    ----------
    trial_returns : array-like, shape (n_obs, n_trials)
        Per-period returns for every strategy configuration you tested.
    selected : int, optional
        Column index of the strategy you would deploy. Defaults to the highest
        in-sample Sharpe ratio, which is what a researcher would actually pick.

    Returns
    -------
    dict
        ``observed_sr``, ``expected_max_sharpe``, ``dsr``, ``psr`` (undeflated,
        for contrast), ``n_trials``, ``n_obs`` and ``selected``.
    """
    m = np.asarray(trial_returns, dtype=float)
    if m.ndim != 2:
        raise ValueError("trial_returns must be 2-D (n_obs, n_trials)")
    n_obs, n_trials = m.shape
    if n_trials < 2:
        raise ValueError("need at least 2 trials to estimate Sharpe dispersion")

    sharpes = np.array([sharpe_ratio(m[:, j]) for j in range(n_trials)])
    if selected is None:
        selected = int(np.argmax(sharpes))

    chosen = m[:, selected]
    _, skew, kurt = sample_moments(chosen)
    observed_sr = float(sharpes[selected])
    sr_var = float(sharpes.var(ddof=1))
    sr0 = expected_max_sharpe(n_trials, sr_var)

    return {
        "selected": selected,
        "n_obs": n_obs,
        "n_trials": n_trials,
        "observed_sr": observed_sr,
        "sr_variance": sr_var,
        "expected_max_sharpe": sr0,
        "psr": psr_from_moments(observed_sr, 0.0, n_obs, skew, kurt),
        "dsr": psr_from_moments(observed_sr, sr0, n_obs, skew, kurt),
    }
