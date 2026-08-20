"""sharpecheck -- is your backtest's Sharpe ratio real, or did you test a thousand strategies?

The package answers one question with four independent tools:

- :func:`deflated_sharpe_ratio` -- corrects the Sharpe ratio for how many
  strategies were tried, how long the record is, and how non-normal it is.
- :func:`cscv` -- estimates the probability that the in-sample winner is noise.
- :func:`minimum_backtest_length` -- how much data the claim needs to be credible.
- :func:`sharpe_haircut` -- a multiple-testing discount from a different lineage.

:func:`audit` runs all of them and prints a verdict.
"""

from .cv import CombinatorialPurgedCV, PurgedKFold, purged_indices
from .dsr import deflate, deflated_sharpe_ratio, expected_max_sharpe
from .haircut import HaircutResult, adjusted_pvalues, sharpe_haircut
from .minbtl import minimum_backtest_length, minimum_backtest_length_approx
from .pbo import PBOResult, cscv, probability_of_backtest_overfitting
from .psr import min_track_record_length, probabilistic_sharpe_ratio, psr_from_moments
from .report import Verdict, audit
from .sharpe import annualise, deannualise, sample_moments, sharpe_ratio
from .synthetic import overfit_selection, random_strategies, skilled_strategy

__version__ = "0.1.0"

__all__ = [
    "CombinatorialPurgedCV", "PurgedKFold", "purged_indices",
    "deflate", "deflated_sharpe_ratio", "expected_max_sharpe",
    "HaircutResult", "adjusted_pvalues", "sharpe_haircut",
    "minimum_backtest_length", "minimum_backtest_length_approx",
    "PBOResult", "cscv", "probability_of_backtest_overfitting",
    "min_track_record_length", "probabilistic_sharpe_ratio", "psr_from_moments",
    "Verdict", "audit",
    "annualise", "deannualise", "sample_moments", "sharpe_ratio",
    "overfit_selection", "random_strategies", "skilled_strategy",
    "__version__",
]
