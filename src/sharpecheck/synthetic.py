"""Synthetic strategy generators, for demonstrating what noise can look like.

Everything here is deliberately worthless. The point of a package that judges
backtests is that you can hand it data with a *known* answer -- returns drawn
from a distribution with zero true Sharpe ratio -- and confirm it reaches the
right verdict.
"""

from __future__ import annotations

import numpy as np

__all__ = ["random_strategies", "skilled_strategy", "overfit_selection"]


def random_strategies(
    n_obs: int = 1260,
    n_trials: int = 1000,
    annual_vol: float = 0.15,
    periods_per_year: int = 252,
    seed: int | None = 0,
) -> np.ndarray:
    """Returns for ``n_trials`` strategies with a true Sharpe ratio of exactly zero.

    Defaults are five years of daily data across a thousand configurations --
    roughly what one afternoon of parameter sweeping produces.

    Returns
    -------
    np.ndarray, shape (n_obs, n_trials)
    """
    rng = np.random.default_rng(seed)
    per_period_vol = annual_vol / np.sqrt(periods_per_year)
    return rng.normal(0.0, per_period_vol, size=(n_obs, n_trials))


def skilled_strategy(
    n_obs: int = 1260,
    annual_sr: float = 1.0,
    annual_vol: float = 0.15,
    periods_per_year: int = 252,
    seed: int | None = 0,
) -> np.ndarray:
    """Returns for a single strategy with genuine, known skill.

    The control case: a package that rejects everything is as useless as one
    that accepts everything, so the test suite needs a strategy that *should*
    survive deflation.
    """
    rng = np.random.default_rng(seed)
    per_period_vol = annual_vol / np.sqrt(periods_per_year)
    per_period_mean = (annual_sr / np.sqrt(periods_per_year)) * per_period_vol
    return rng.normal(per_period_mean, per_period_vol, size=n_obs)


def overfit_selection(
    n_obs: int = 1260,
    n_trials: int = 1000,
    seed: int | None = 0,
    **kwargs,
) -> tuple[np.ndarray, int]:
    """A trials matrix plus the index a naive researcher would select from it.

    Returns
    -------
    (matrix, index)
        ``matrix`` has shape ``(n_obs, n_trials)``; ``index`` is the column with
        the highest in-sample Sharpe ratio.
    """
    m = random_strategies(n_obs=n_obs, n_trials=n_trials, seed=seed, **kwargs)
    sharpes = m.mean(axis=0) / m.std(axis=0, ddof=1)
    return m, int(np.argmax(sharpes))
