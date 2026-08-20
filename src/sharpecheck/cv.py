"""Cross-validation that does not leak through overlapping labels.

Standard k-fold cross-validation is invalid on financial data. A label observed
at time t is usually built from information spanning [t, t+h], so a training
observation whose label window overlaps the test window has seen the test
period. The fold then scores well for a reason that has nothing to do with
skill. Purging removes those overlapping observations; embargoing additionally
drops a buffer immediately after the test window, where serial correlation
would otherwise carry information across the boundary.

Reference
---------
Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*, chapter 7.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

__all__ = ["purged_indices", "PurgedKFold", "CombinatorialPurgedCV"]


def purged_indices(
    label_end_times: pd.Series,
    test_start,
    test_end,
    embargo_pct: float = 0.0,
) -> np.ndarray:
    """Positions of training observations that survive purging and embargoing.

    Parameters
    ----------
    label_end_times : pd.Series
        Indexed by label start time, valued at label end time. For a 5-day
        forward return the value is the index shifted 5 periods ahead.
    test_start, test_end
        Bounds of the test window, in the same units as the index.
    embargo_pct : float
        Fraction of the total sample to drop immediately after ``test_end``.
    """
    if not isinstance(label_end_times, pd.Series):
        raise TypeError("label_end_times must be a pandas Series")
    if embargo_pct < 0:
        raise ValueError("embargo_pct must be non-negative")

    t1 = label_end_times
    n = len(t1)
    embargo_n = int(n * embargo_pct)

    # A training label overlaps the test window if it starts before the test
    # ends AND finishes after the test begins.
    overlaps = (t1.index <= test_end) & (t1.values >= test_start)

    if embargo_n > 0:
        after = np.searchsorted(t1.index.values, np.datetime64(test_end)
                                if isinstance(t1.index, pd.DatetimeIndex) else test_end,
                                side="right")
        embargo_mask = np.zeros(n, dtype=bool)
        embargo_mask[after : after + embargo_n] = True
        overlaps = overlaps | embargo_mask

    return np.flatnonzero(~overlaps)


class PurgedKFold:
    """K-fold cross-validation with purging and an embargo.

    Test folds are contiguous in time, which matters: shuffled folds destroy the
    time ordering that purging depends on.

    Examples
    --------
    >>> cv = PurgedKFold(n_splits=5, embargo_pct=0.01)
    >>> for train, test in cv.split(label_end_times):   # doctest: +SKIP
    ...     model.fit(X.iloc[train], y.iloc[train])
    """

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.0):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if embargo_pct < 0:
            raise ValueError("embargo_pct must be non-negative")
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def get_n_splits(self, *_args, **_kwargs) -> int:
        return self.n_splits

    def split(self, label_end_times: pd.Series):
        """Yield ``(train_positions, test_positions)`` for each fold."""
        if not isinstance(label_end_times, pd.Series):
            raise TypeError("label_end_times must be a pandas Series")
        if not label_end_times.index.is_monotonic_increasing:
            raise ValueError("label_end_times must be sorted by index")

        n = len(label_end_times)
        if self.n_splits > n:
            raise ValueError("n_splits cannot exceed the number of observations")

        for fold in np.array_split(np.arange(n), self.n_splits):
            test_positions = fold
            test_start = label_end_times.index[fold[0]]
            test_end = label_end_times.iloc[fold[-1]]
            train_positions = purged_indices(
                label_end_times, test_start, test_end, self.embargo_pct
            )
            yield train_positions, test_positions


class CombinatorialPurgedCV:
    """Purged CV over every combination of ``n_test_groups`` held-out blocks.

    A single train/test split gives one out-of-sample path, and one path is a
    sample of size one. This generates ``C(n_groups, n_test_groups)`` splits, so
    performance can be reported as a distribution rather than a point estimate --
    which is the input :func:`sharpecheck.cscv` needs to compute PBO.
    """

    def __init__(self, n_groups: int = 6, n_test_groups: int = 2, embargo_pct: float = 0.0):
        if n_groups < 2:
            raise ValueError("n_groups must be >= 2")
        if not 1 <= n_test_groups < n_groups:
            raise ValueError("n_test_groups must be in [1, n_groups)")
        if embargo_pct < 0:
            raise ValueError("embargo_pct must be non-negative")
        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.embargo_pct = embargo_pct

    def get_n_splits(self, *_args, **_kwargs) -> int:
        from math import comb
        return comb(self.n_groups, self.n_test_groups)

    def split(self, label_end_times: pd.Series):
        """Yield ``(train_positions, test_positions)`` for each combination."""
        if not isinstance(label_end_times, pd.Series):
            raise TypeError("label_end_times must be a pandas Series")
        if not label_end_times.index.is_monotonic_increasing:
            raise ValueError("label_end_times must be sorted by index")

        n = len(label_end_times)
        groups = np.array_split(np.arange(n), self.n_groups)

        for test_groups in combinations(range(self.n_groups), self.n_test_groups):
            test_positions = np.concatenate([groups[g] for g in test_groups])
            train_positions = np.arange(n)
            # Purge against every held-out block independently, then intersect,
            # because the test blocks need not be contiguous.
            for g in test_groups:
                block = groups[g]
                survivors = purged_indices(
                    label_end_times,
                    label_end_times.index[block[0]],
                    label_end_times.iloc[block[-1]],
                    self.embargo_pct,
                )
                train_positions = np.intersect1d(train_positions, survivors)
            train_positions = np.setdiff1d(train_positions, test_positions)
            yield train_positions, np.sort(test_positions)
