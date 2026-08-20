import numpy as np
import pytest

from sharpecheck import (
    annualise,
    deannualise,
    min_track_record_length,
    probabilistic_sharpe_ratio,
    psr_from_moments,
    sample_moments,
    sharpe_ratio,
    skilled_strategy,
)


def test_sharpe_of_known_series():
    r = np.array([0.01, 0.02, 0.03, 0.04])
    assert sharpe_ratio(r) == pytest.approx(r.mean() / r.std(ddof=1))


def test_annualise_roundtrip():
    assert deannualise(annualise(0.05, 252), 252) == pytest.approx(0.05)


def test_gaussian_kurtosis_is_three_not_zero():
    """sample_moments returns non-excess kurtosis; getting this wrong silently
    breaks every downstream formula."""
    rng = np.random.default_rng(0)
    _, skew, kurt = sample_moments(rng.normal(size=200_000))
    assert skew == pytest.approx(0.0, abs=0.02)
    assert kurt == pytest.approx(3.0, abs=0.05)


def test_psr_against_own_sharpe_is_one_half():
    """Benchmarking a track record against its own point estimate must give 0.5."""
    r = skilled_strategy(n_obs=1000, annual_sr=1.0, seed=1)
    assert probabilistic_sharpe_ratio(r, benchmark_sr=sharpe_ratio(r)) == pytest.approx(0.5)


def test_psr_increases_with_track_length():
    a = psr_from_moments(0.05, 0.0, n_obs=100, skew=0.0, kurtosis=3.0)
    b = psr_from_moments(0.05, 0.0, n_obs=1000, skew=0.0, kurtosis=3.0)
    assert b > a


def test_psr_penalises_negative_skew_and_fat_tails():
    base = psr_from_moments(0.05, 0.0, 1000, skew=0.0, kurtosis=3.0)
    skewed = psr_from_moments(0.05, 0.0, 1000, skew=-1.5, kurtosis=3.0)
    fat = psr_from_moments(0.05, 0.0, 1000, skew=0.0, kurtosis=9.0)
    assert skewed < base
    assert fat < base


def test_min_track_record_length_infinite_below_benchmark():
    assert min_track_record_length(0.01, 0.05, 0.0, 3.0) == float("inf")


def test_min_track_record_length_shrinks_as_edge_grows():
    small = min_track_record_length(0.02, 0.0, 0.0, 3.0)
    large = min_track_record_length(0.10, 0.0, 0.0, 3.0)
    assert large < small


def test_rejects_degenerate_input():
    with pytest.raises(ValueError):
        sharpe_ratio([0.01])
    with pytest.raises(ValueError):
        sharpe_ratio([0.01, 0.01, 0.01])
