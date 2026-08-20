"""Probabilistic Sharpe Ratio and minimum track record length.

Reference
---------
Bailey, D. H. and Lopez de Prado, M. (2012). "The Sharpe Ratio Efficient
Frontier." *Journal of Risk* 15(2), 3-44.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .sharpe import sample_moments, sharpe_ratio

__all__ = ["psr_from_moments", "probabilistic_sharpe_ratio", "min_track_record_length"]


def _psr_denominator(sr: float, skew: float, kurtosis: float) -> float:
    """The variance term under the PSR square root, with a validity check.

    ``1 - skew*SR + (kurtosis-1)/4 * SR^2`` is an estimate of the asymptotic
    variance of the Sharpe estimator. It is not guaranteed positive for extreme
    sample moments; when it is not, the PSR is simply undefined rather than
    quietly complex-valued.
    """
    var = 1.0 - skew * sr + ((kurtosis - 1.0) / 4.0) * sr**2
    if var <= 0:
        raise ValueError(
            "PSR variance term is non-positive (skew=%.4f, kurtosis=%.4f, sr=%.4f); "
            "the asymptotic approximation does not hold for these moments" % (skew, kurtosis, sr)
        )
    return float(np.sqrt(var))


def psr_from_moments(
    observed_sr: float,
    benchmark_sr: float,
    n_obs: int,
    skew: float,
    kurtosis: float,
) -> float:
    """PSR computed directly from summary statistics.

    All Sharpe ratios must be **per-period**. ``kurtosis`` is non-excess.

    Returns
    -------
    float
        Probability in ``[0, 1]`` that the true Sharpe ratio exceeds
        ``benchmark_sr``, given the observed track record.
    """
    if n_obs < 2:
        raise ValueError("need at least 2 observations")
    denom = _psr_denominator(observed_sr, skew, kurtosis)
    z = (observed_sr - benchmark_sr) * np.sqrt(n_obs - 1) / denom
    return float(norm.cdf(z))


def probabilistic_sharpe_ratio(returns, benchmark_sr: float = 0.0) -> float:
    """PSR for a return series against a benchmark Sharpe ratio.

    ``benchmark_sr`` is per-period. Use :func:`sharpecheck.deannualise` if you
    are thinking in annual terms.
    """
    n, skew, kurt = sample_moments(returns)
    sr = sharpe_ratio(returns)
    return psr_from_moments(sr, benchmark_sr, n, skew, kurt)


def min_track_record_length(
    observed_sr: float,
    benchmark_sr: float,
    skew: float,
    kurtosis: float,
    confidence: float = 0.95,
) -> float:
    """Observations needed for the PSR to clear ``confidence``.

    Answers: "how long must this track record be before I can say, at 95%
    confidence, that its Sharpe ratio genuinely exceeds the benchmark?"
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    if observed_sr <= benchmark_sr:
        return float("inf")
    var = _psr_denominator(observed_sr, skew, kurtosis) ** 2
    return float(1.0 + var * (norm.ppf(confidence) / (observed_sr - benchmark_sr)) ** 2)
