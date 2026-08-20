"""Manufacture a Sharpe ratio of 1.5 from pure noise, then reject it.

Every return series here is drawn from a distribution with a true Sharpe ratio
of exactly zero. Nothing in this file contains any signal. The best of the batch
still produces a track record most researchers would deploy -- and the point of
the exercise is that the deflated statistics know better.

Run:
    python examples/false_discovery.py
    python examples/false_discovery.py --quiet     # no plot, for CI
"""

from __future__ import annotations

import argparse

import numpy as np

import sharpecheck as sc

N_TRIALS = 1000
N_OBS = 1260          # five years of daily data
PERIODS = 252
SEED = 7


def main(quiet: bool = False) -> None:
    print(__doc__.strip())
    print()

    m = sc.random_strategies(n_obs=N_OBS, n_trials=N_TRIALS, seed=SEED)
    sharpes = np.array([sc.sharpe_ratio(m[:, j]) for j in range(N_TRIALS)])
    annual = sharpes * np.sqrt(PERIODS)
    best = int(np.argmax(sharpes))

    print(f"Tested {N_TRIALS:,} strategies over {N_OBS:,} days. True Sharpe of each: 0.00")
    print(f"  Best annualised Sharpe found : {annual[best]:.3f}")
    print(f"  Median across all trials     : {np.median(annual):+.3f}")
    print(f"  Worst                        : {annual.min():+.3f}")
    print()

    verdict = sc.audit(m, periods_per_year=PERIODS, n_partitions=10)
    print(verdict)
    print()

    print("Reading the result")
    print("-" * 66)
    print(f"  A naive PSR says the true Sharpe is positive with probability")
    print(f"  {verdict.psr:.4f}. That is the number a backtest report would quote,")
    print(f"  and it is not wrong -- this series really does have a positive")
    print(f"  sample mean. It is simply answering the wrong question.")
    print()
    print(f"  The right question is whether {annual[best]:.2f} beats what the *best of")
    print(f"  {N_TRIALS:,} coin flips* would give you, which is {verdict.deflated_benchmark_annual:.2f}.")
    print(f"  Against that benchmark the probability collapses to {verdict.dsr:.4f}.")
    print()
    print(f"  Minimum backtest length for a Sharpe of {verdict.observed_sr_annual:.2f} after")
    print(f"  {N_TRIALS:,} trials is {verdict.min_backtest_years:.1f} years. We have {verdict.actual_years:.1f}.")
    print("-" * 66)
    print()

    haircuts = [sc.sharpe_haircut(annual[best], n_obs=N_OBS / PERIODS, n_tests=N_TRIALS, method=mth)
                for mth in ("bonferroni", "holm", "bhy")]
    print("Multiple-testing haircuts (Harvey & Liu 2015):")
    for h in haircuts:
        print(f"  {h}")
    print()

    if quiet:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    ax1.hist(annual, bins=50, color="#8899bb", edgecolor="white", linewidth=0.5)
    ax1.axvline(0, color="#555", lw=1, ls=":", label="true Sharpe of every strategy")
    ax1.axvline(verdict.deflated_benchmark_annual, color="#c1440e", lw=1.8,
                label=f"expected max under null ({verdict.deflated_benchmark_annual:.2f})")
    ax1.axvline(annual[best], color="#1a7f5a", lw=1.8,
                label=f"best observed ({annual[best]:.2f})")
    ax1.set_xlabel("Annualised Sharpe ratio")
    ax1.set_ylabel("Strategies")
    ax1.set_title(f"{N_TRIALS:,} strategies, none with any edge", fontsize=11)
    ax1.legend(fontsize=8, frameon=False)

    equity = np.cumprod(1.0 + m[:, best])
    ax2.plot(equity, color="#1a7f5a", lw=1.4)
    ax2.set_xlabel("Trading day")
    ax2.set_ylabel("Cumulative return")
    ax2.set_title(f"The winner's equity curve (PSR {verdict.psr:.4f}, DSR {verdict.dsr:.4f})",
                  fontsize=11)
    ax2.axhline(1.0, color="#555", lw=0.8, ls=":")

    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    out = "examples/figures/false_discovery.png"
    fig.savefig(out, dpi=140)
    print(f"Saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quiet", action="store_true", help="skip the plot")
    main(**vars(ap.parse_args()))
