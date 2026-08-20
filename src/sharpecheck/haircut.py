"""Multiple-testing haircuts for Sharpe ratios.

A different lineage from the deflation family: rather than modelling the maximum
of N trials, this adjusts an observed p-value for the number of tests run and
then scales the Sharpe ratio down by the same factor the t-statistic loses.

Reference
---------
Harvey, C. R. and Liu, Y. (2015). "Backtesting." *Journal of Portfolio
Management* 42(1), 13-28.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

__all__ = ["HaircutResult", "sharpe_haircut", "adjusted_pvalues"]


@dataclass
class HaircutResult:
    """Sharpe ratio before and after a multiple-testing adjustment."""

    method: str
    observed_sr: float
    adjusted_sr: float
    observed_pvalue: float
    adjusted_pvalue: float
    n_tests: int

    @property
    def haircut(self) -> float:
        """Fraction of the Sharpe ratio removed by the adjustment, in ``[0, 1]``."""
        if self.observed_sr == 0:
            return 0.0
        return float(1.0 - self.adjusted_sr / self.observed_sr)

    def __str__(self) -> str:
        return (
            f"{self.method}: SR {self.observed_sr:.3f} -> {self.adjusted_sr:.3f} "
            f"({self.haircut:.1%} haircut, p {self.observed_pvalue:.4g} -> "
            f"{self.adjusted_pvalue:.4g}, {self.n_tests} tests)"
        )


def adjusted_pvalues(pvalues, method: str = "bhy"):
    """Adjust a family of p-values for multiple testing.

    Parameters
    ----------
    pvalues : array-like
        Raw p-values, one per test.
    method : {'bonferroni', 'holm', 'bhy'}
        ``bonferroni`` controls family-wise error rate and is the harshest.
        ``holm`` also controls FWER but is uniformly more powerful.
        ``bhy`` (Benjamini-Yekutieli) controls false discovery rate under
        arbitrary dependence, which is the realistic assumption for strategy
        backtests that share data.

    Returns
    -------
    np.ndarray
        Adjusted p-values in the original ordering, clipped to ``[0, 1]``.
    """
    p = np.asarray(pvalues, dtype=float).ravel()
    if p.size == 0:
        raise ValueError("pvalues must be non-empty")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("pvalues must lie in [0, 1]")

    m = p.size
    method = method.lower()

    if method == "bonferroni":
        return np.clip(p * m, 0.0, 1.0)

    order = np.argsort(p)
    p_sorted = p[order]
    out_sorted = np.empty(m, dtype=float)

    if method == "holm":
        # Step-down: enforce monotonicity via a running maximum.
        scaled = (m - np.arange(m)) * p_sorted
        out_sorted = np.maximum.accumulate(scaled)
    elif method == "bhy":
        # Step-up with the harmonic-sum penalty for arbitrary dependence.
        c_m = np.sum(1.0 / np.arange(1, m + 1))
        scaled = p_sorted * m * c_m / np.arange(1, m + 1)
        out_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    else:
        raise ValueError("method must be one of 'bonferroni', 'holm', 'bhy'")

    out = np.empty(m, dtype=float)
    out[order] = np.clip(out_sorted, 0.0, 1.0)
    return out


def sharpe_haircut(
    observed_sr: float,
    n_obs: int,
    n_tests: int,
    method: str = "bhy",
) -> HaircutResult:
    """Discount an annual Sharpe ratio for the number of strategies tested.

    The adjusted Sharpe is scaled by the ratio of adjusted to observed
    t-statistic, following Harvey and Liu: whatever fraction of statistical
    significance survives the correction is the fraction of the Sharpe ratio you
    are entitled to claim.

    Parameters
    ----------
    observed_sr : float
        Annualised Sharpe ratio of the selected strategy.
    n_obs : int
        Number of years in the track record. The t-statistic of an annualised
        Sharpe over ``n_obs`` years is ``SR * sqrt(n_obs)``.
    n_tests : int
        Total number of strategies tested, including discarded ones.
    method : {'bonferroni', 'holm', 'bhy'}
        See :func:`adjusted_pvalues`. Holm and BHY are evaluated at the most
        favourable position for the observed test, so the haircut they report is
        a lower bound.
    """
    if n_obs <= 0:
        raise ValueError("n_obs must be positive")
    if n_tests < 1:
        raise ValueError("n_tests must be >= 1")
    if observed_sr <= 0:
        raise ValueError("observed_sr must be positive for a haircut to be meaningful")

    t_obs = observed_sr * np.sqrt(n_obs)
    p_obs = float(2.0 * (1.0 - norm.cdf(abs(t_obs))))

    method = method.lower()
    if method == "bonferroni":
        p_adj = min(1.0, p_obs * n_tests)
    elif method == "holm":
        p_adj = min(1.0, p_obs * n_tests)  # best case: smallest p-value in the family
    elif method == "bhy":
        # For the most significant test in a family of n_tests, the BHY
        # threshold scales Bonferroni by the harmonic sum c(m) = sum(1/i).
        c_m = float(np.sum(1.0 / np.arange(1, n_tests + 1)))
        p_adj = min(1.0, p_obs * n_tests * c_m)
    else:
        raise ValueError("method must be one of 'bonferroni', 'holm', 'bhy'")

    # Guard against total annihilation of the t-stat, which would make the
    # adjusted Sharpe exactly zero and the haircut exactly 100%.
    p_adj = min(p_adj, 1.0 - 1e-12)
    t_adj = float(norm.ppf(1.0 - p_adj / 2.0))
    adjusted_sr = float(observed_sr * t_adj / t_obs)

    return HaircutResult(
        method=method,
        observed_sr=float(observed_sr),
        adjusted_sr=adjusted_sr,
        observed_pvalue=p_obs,
        adjusted_pvalue=float(p_adj),
        n_tests=int(n_tests),
    )
