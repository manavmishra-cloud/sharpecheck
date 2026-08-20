import numpy as np
import pytest

from sharpecheck import adjusted_pvalues, sharpe_haircut


def test_bonferroni_scales_by_test_count():
    assert adjusted_pvalues([0.01], "bonferroni")[0] == pytest.approx(0.01)
    assert adjusted_pvalues([0.01, 0.5], "bonferroni")[0] == pytest.approx(0.02)


def test_adjustments_never_exceed_one():
    for m in ("bonferroni", "holm", "bhy"):
        assert np.all(adjusted_pvalues([0.4, 0.5, 0.6, 0.9], m) <= 1.0)


def test_adjusted_pvalues_are_never_smaller_than_raw():
    p = np.array([0.001, 0.01, 0.03, 0.2, 0.7])
    for m in ("bonferroni", "holm", "bhy"):
        assert np.all(adjusted_pvalues(p, m) >= p - 1e-12)


def test_holm_is_less_conservative_than_bonferroni():
    p = np.array([0.001, 0.01, 0.03, 0.2, 0.7])
    assert np.all(adjusted_pvalues(p, "holm") <= adjusted_pvalues(p, "bonferroni") + 1e-12)


def test_adjustment_preserves_input_order():
    p = np.array([0.7, 0.001, 0.03])
    adj = adjusted_pvalues(p, "holm")
    assert adj[1] < adj[2] < adj[0]


def test_haircut_grows_with_number_of_tests():
    few = sharpe_haircut(1.5, n_obs=10, n_tests=2)
    many = sharpe_haircut(1.5, n_obs=10, n_tests=500)
    assert many.haircut > few.haircut


def test_single_test_leaves_sharpe_almost_intact():
    r = sharpe_haircut(1.5, n_obs=10, n_tests=1)
    assert r.haircut == pytest.approx(0.0, abs=1e-9)


def test_bhy_is_harsher_than_bonferroni_at_scale():
    """BHY multiplies by the harmonic sum on top of the test count."""
    b = sharpe_haircut(2.0, n_obs=10, n_tests=100, method="bonferroni")
    y = sharpe_haircut(2.0, n_obs=10, n_tests=100, method="bhy")
    assert y.adjusted_pvalue >= b.adjusted_pvalue


def test_rejects_invalid_input():
    with pytest.raises(ValueError):
        sharpe_haircut(-1.0, n_obs=10, n_tests=5)
    with pytest.raises(ValueError):
        sharpe_haircut(1.0, n_obs=10, n_tests=5, method="nonsense")
