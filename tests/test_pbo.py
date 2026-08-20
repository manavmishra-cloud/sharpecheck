import numpy as np
import pytest

from sharpecheck import cscv, probability_of_backtest_overfitting, random_strategies


def test_pbo_centred_on_half_for_noise():
    """The statistically correct claim about CSCV on worthless strategies.

    A single matrix is a wide draw (observed range 0.27-0.77 across seeds), so
    the meaningful assertion is about the mean over independent matrices, not
    about any one of them.
    """
    pbos = [
        probability_of_backtest_overfitting(random_strategies(1000, 100, seed=s), n_partitions=8)
        for s in range(16)
    ]
    assert np.mean(pbos) == pytest.approx(0.5, abs=0.12)


def test_is_winner_beats_oos_on_a_planted_edge():
    """When one strategy genuinely dominates, selection is not overfitting."""
    rng = np.random.default_rng(0)
    m = rng.normal(0.0, 0.01, size=(1000, 20))
    m[:, 3] += 0.004          # a large, persistent, real edge
    assert probability_of_backtest_overfitting(m, n_partitions=8) < 0.1


def test_split_count_matches_binomial_coefficient():
    from math import comb
    r = cscv(random_strategies(400, 10, seed=0), n_partitions=8)
    assert r.n_splits == comb(8, 4)


def test_ranks_stay_strictly_inside_unit_interval():
    """Guards the (n_trials + 1) denominator: a rank of 0 or 1 makes the logit infinite."""
    r = cscv(random_strategies(400, 10, seed=1), n_partitions=6)
    assert r.ranks.min() > 0.0 and r.ranks.max() < 1.0
    assert np.all(np.isfinite(r.logits))


def test_degradation_is_positive_for_noise():
    r = cscv(random_strategies(1000, 100, seed=4), n_partitions=8)
    assert r.performance_degradation > 0


def test_rejects_odd_partition_count():
    with pytest.raises(ValueError):
        cscv(random_strategies(400, 10, seed=0), n_partitions=7)


def test_accepts_custom_metric():
    m = random_strategies(400, 10, seed=0)
    r = cscv(m, n_partitions=6, metric=lambda x: float(x.mean()))
    assert 0.0 <= r.pbo <= 1.0
