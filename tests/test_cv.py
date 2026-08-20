import numpy as np
import pandas as pd
import pytest

from sharpecheck import CombinatorialPurgedCV, PurgedKFold


@pytest.fixture
def labels():
    """100 daily observations, each labelled by a 5-day forward window."""
    idx = pd.date_range("2024-01-01", periods=100, freq="D")
    return pd.Series(idx.shift(5, freq="D"), index=idx)


def test_no_train_label_overlaps_the_test_window(labels):
    for train, test in PurgedKFold(n_splits=5).split(labels):
        t_start = labels.index[test[0]]
        t_end = labels.iloc[test[-1]]
        starts = labels.index[train]
        ends = labels.iloc[train].values
        assert not np.any((starts <= t_end) & (ends >= t_start))


def test_purging_actually_removes_observations(labels):
    """Without purging, train + test would exactly partition the sample."""
    for train, test in PurgedKFold(n_splits=5).split(labels):
        assert len(train) + len(test) < len(labels)


def test_embargo_shrinks_the_training_set(labels):
    plain = sum(len(t) for t, _ in PurgedKFold(5, embargo_pct=0.0).split(labels))
    embargoed = sum(len(t) for t, _ in PurgedKFold(5, embargo_pct=0.10).split(labels))
    assert embargoed < plain


def test_train_and_test_never_intersect(labels):
    for train, test in PurgedKFold(n_splits=4).split(labels):
        assert len(np.intersect1d(train, test)) == 0


def test_every_observation_is_tested_exactly_once(labels):
    seen = np.concatenate([test for _, test in PurgedKFold(n_splits=5).split(labels)])
    assert np.array_equal(np.sort(seen), np.arange(len(labels)))


def test_combinatorial_cv_generates_all_paths(labels):
    from math import comb
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    splits = list(cv.split(labels))
    assert len(splits) == comb(6, 2) == cv.get_n_splits()


def test_combinatorial_cv_purges_every_held_out_block(labels):
    cv = CombinatorialPurgedCV(n_groups=6, n_test_groups=2)
    for train, test in cv.split(labels):
        assert len(np.intersect1d(train, test)) == 0
        assert len(train) + len(test) <= len(labels)


def test_rejects_unsorted_index():
    idx = pd.to_datetime(["2024-01-03", "2024-01-01", "2024-01-02"])
    s = pd.Series(idx, index=idx)
    with pytest.raises(ValueError):
        list(PurgedKFold(n_splits=2).split(s))


def test_rejects_bad_parameters():
    with pytest.raises(ValueError):
        PurgedKFold(n_splits=1)
    with pytest.raises(ValueError):
        CombinatorialPurgedCV(n_groups=4, n_test_groups=4)
