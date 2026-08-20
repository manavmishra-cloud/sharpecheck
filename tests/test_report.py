import numpy as np
import pytest

from sharpecheck import audit, random_strategies


def test_audit_fails_pure_noise():
    v = audit(random_strategies(1260, 500, seed=7), n_partitions=8)
    assert not v.passes
    assert not v.passes_dsr


def test_audit_reports_the_trap_explicitly():
    """PSR should look convincing while DSR does not -- that contrast is the product."""
    v = audit(random_strategies(1260, 1000, seed=7), n_partitions=8)
    assert v.psr > 0.95 > v.dsr


def test_expected_max_benchmark_is_material():
    v = audit(random_strategies(1260, 1000, seed=7), n_partitions=8)
    assert v.deflated_benchmark_annual > 1.0


def test_verdict_renders_without_error():
    text = str(audit(random_strategies(500, 20, seed=1), n_partitions=6))
    assert "VERDICT" in text and "DSR" in text and "PBO" in text


def test_years_scale_with_frequency():
    m = random_strategies(504, 20, seed=1)
    assert audit(m, periods_per_year=252, n_partitions=6).actual_years == pytest.approx(2.0)
    assert audit(m, periods_per_year=52, n_partitions=6).actual_years == pytest.approx(504 / 52)


def test_audit_rejects_one_dimensional_input():
    with pytest.raises(ValueError):
        audit(np.zeros(100))
