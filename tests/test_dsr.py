import numpy as np
import pytest

from sharpecheck import (
    deflate,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    random_strategies,
    sharpe_ratio,
    skilled_strategy,
)


def test_expected_max_grows_with_trial_count():
    a = expected_max_sharpe(10, sr_variance=0.01)
    b = expected_max_sharpe(10_000, sr_variance=0.01)
    assert b > a > 0


def test_single_trial_has_no_selection_bias():
    assert expected_max_sharpe(1, sr_variance=0.01) == 0.0


def test_expected_max_matches_simulation():
    """The Gumbel approximation should track a brute-force maximum closely."""
    rng = np.random.default_rng(0)
    n_trials, sd = 500, 0.1
    sims = rng.normal(0.0, sd, size=(4000, n_trials)).max(axis=1)
    assert expected_max_sharpe(n_trials, sd**2) == pytest.approx(sims.mean(), rel=0.05)


def test_pure_noise_is_rejected():
    """The headline claim: the best of 1000 worthless strategies must not pass."""
    m = random_strategies(n_obs=1260, n_trials=1000, seed=7)
    d = deflate(m)
    assert d["psr"] > 0.95, "undeflated PSR should look convincing -- that is the trap"
    assert d["dsr"] < 0.95, "deflated Sharpe must reject a selection from pure noise"


def test_noise_rejected_across_many_seeds():
    fails = sum(deflate(random_strategies(1260, 500, seed=s))["dsr"] < 0.95 for s in range(10))
    assert fails >= 9, f"expected near-universal rejection of noise, got {fails}/10"


def test_genuine_edge_survives_when_untested():
    """A package that rejects everything is as useless as one that accepts everything."""
    r = skilled_strategy(n_obs=2520, annual_sr=1.5, seed=3)
    n = r.size
    dsr = deflated_sharpe_ratio(sharpe_ratio(r), sr_variance=0.0, n_trials=1, n_obs=n)
    assert dsr > 0.95


def test_more_trials_lowers_dsr_for_same_track_record():
    sr, n = 0.08, 1260
    few = deflated_sharpe_ratio(sr, sr_variance=0.001, n_trials=5, n_obs=n)
    many = deflated_sharpe_ratio(sr, sr_variance=0.001, n_trials=5000, n_obs=n)
    assert many < few


def test_deflate_selects_best_by_default():
    m = random_strategies(n_obs=500, n_trials=50, seed=2)
    d = deflate(m)
    sharpes = [sharpe_ratio(m[:, j]) for j in range(50)]
    assert d["selected"] == int(np.argmax(sharpes))


def test_deflate_rejects_bad_shapes():
    with pytest.raises(ValueError):
        deflate(np.zeros(10))
    with pytest.raises(ValueError):
        deflate(random_strategies(100, 1, seed=0))
