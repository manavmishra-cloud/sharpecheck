"""A single call that runs every check and returns a verdict."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dsr import deflate
from .minbtl import minimum_backtest_length
from .pbo import cscv
from .sharpe import annualise

__all__ = ["Verdict", "audit"]

#: DSR below this is treated as failing. 0.95 is the conventional bar.
DSR_THRESHOLD = 0.95

#: PBO above this is treated as failing. 0.5 means the in-sample winner is a
#: coin flip out of sample, so anything approaching it is disqualifying.
PBO_THRESHOLD = 0.5


@dataclass
class Verdict:
    """Result of a full audit, with a pass/fail on each independent check."""

    observed_sr_annual: float
    deflated_benchmark_annual: float
    dsr: float
    psr: float
    pbo: float
    min_backtest_years: float
    actual_years: float
    n_trials: int
    n_obs: int
    detail: dict = field(default_factory=dict, repr=False)

    @property
    def passes_dsr(self) -> bool:
        return self.dsr >= DSR_THRESHOLD

    @property
    def passes_pbo(self) -> bool:
        return self.pbo < PBO_THRESHOLD

    @property
    def passes_length(self) -> bool:
        return self.actual_years >= self.min_backtest_years

    @property
    def passes(self) -> bool:
        """True only if every check passes. Deliberately unforgiving."""
        return self.passes_dsr and self.passes_pbo and self.passes_length

    def __str__(self) -> str:
        def mark(ok: bool) -> str:
            return "PASS" if ok else "FAIL"

        width = 66
        lines = [
            "=" * width,
            "  sharpecheck audit",
            "=" * width,
            f"  Trials tested            {self.n_trials:>10,}",
            f"  Observations             {self.n_obs:>10,}  ({self.actual_years:.2f} years)",
            "-" * width,
            f"  Observed Sharpe (ann.)   {self.observed_sr_annual:>10.3f}",
            f"  Expected max under null  {self.deflated_benchmark_annual:>10.3f}"
            "   <- what noise alone gives you",
            "-" * width,
            f"  PSR  (vs zero)           {self.psr:>10.4f}",
            f"  DSR  (vs selection)      {self.dsr:>10.4f}   {mark(self.passes_dsr)}"
            f"  (needs >= {DSR_THRESHOLD})",
            f"  PBO  (CSCV)              {self.pbo:>10.4f}   {mark(self.passes_pbo)}"
            f"  (needs <  {PBO_THRESHOLD})",
            f"  Min backtest length      {self.min_backtest_years:>10.2f}y  "
            f"{mark(self.passes_length)}  (have {self.actual_years:.2f}y)",
            "=" * width,
            f"  VERDICT: {'EDGE SURVIVES ITS OWN SELECTION' if self.passes else 'NOT DISTINGUISHABLE FROM SELECTION BIAS'}",
            "=" * width,
        ]
        return "\n".join(lines)


def audit(
    trial_returns,
    periods_per_year: int = 252,
    selected: int | None = None,
    n_partitions: int = 16,
) -> Verdict:
    """Run DSR, PBO and minimum-backtest-length against a matrix of trials.

    Parameters
    ----------
    trial_returns : array-like, shape (n_obs, n_trials)
        Per-period returns for **every** configuration tested. Passing only the
        strategies that looked good defeats the entire purpose: the trial count
        is the input that drives the correction.
    periods_per_year : int
        252 for daily, 52 weekly, 12 monthly.
    selected : int, optional
        Column to judge. Defaults to the highest in-sample Sharpe ratio.
    n_partitions : int
        Blocks for CSCV. See :func:`sharpecheck.cscv`.

    Returns
    -------
    Verdict
    """
    m = np.asarray(trial_returns, dtype=float)
    if m.ndim != 2:
        raise ValueError("trial_returns must be 2-D (n_obs, n_trials)")

    d = deflate(m, selected=selected)
    pbo_result = cscv(m, n_partitions=n_partitions)

    sr_annual = annualise(d["observed_sr"], periods_per_year)
    years = m.shape[0] / periods_per_year
    min_years = (
        minimum_backtest_length(d["n_trials"], sr_annual) if sr_annual > 0 else float("inf")
    )

    return Verdict(
        observed_sr_annual=sr_annual,
        deflated_benchmark_annual=annualise(d["expected_max_sharpe"], periods_per_year),
        dsr=d["dsr"],
        psr=d["psr"],
        pbo=pbo_result.pbo,
        min_backtest_years=min_years,
        actual_years=years,
        n_trials=d["n_trials"],
        n_obs=d["n_obs"],
        detail={"deflate": d, "pbo": pbo_result},
    )
