# sharpecheck

> Is your backtest's Sharpe ratio real, or did you just test a thousand strategies?

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://github.com/manavmishra-cloud/sharpecheck/actions/workflows/tests.yml/badge.svg)

If you search hard enough over a fixed sample, you will find a strategy that
looks excellent. Not because it has an edge, but because the maximum of many
noisy estimates is large. `sharpecheck` measures how much of a backtest's
performance is explained by that search, and how much is left over.

---

## The problem, in one experiment

Draw a thousand return series from a distribution with a **true Sharpe ratio of
exactly zero**. No signal, no structure, nothing to find. Then do what a
researcher does: keep the best one.

```
Tested 1,000 strategies over 1,260 days. True Sharpe of each: 0.00
  Best annualised Sharpe found : 1.518
  Median across all trials     : -0.005
  Worst                        : -1.361
```

An annualised Sharpe ratio of 1.52 over five years. The Probabilistic Sharpe
Ratio says the true Sharpe is positive with probability **0.9997**, and that
figure is not even wrong — this series really does have a positive sample mean.
It is answering the wrong question.

The right question is whether 1.52 beats what the *best of a thousand coin
flips* would produce. It does not:

```
  Observed Sharpe (ann.)        1.518
  Expected max under null       1.485   <- what noise alone gives you
------------------------------------------------------------------
  PSR  (vs zero)               0.9997
  DSR  (vs selection)          0.5295   FAIL  (needs >= 0.95)
  PBO  (CSCV)                  0.3095   PASS  (needs <  0.5)
  Min backtest length            4.60y  PASS  (have 5.00y)
==================================================================
  VERDICT: NOT DISTINGUISHABLE FROM SELECTION BIAS
```

Reproduce it yourself:

```bash
python examples/false_discovery.py
```

![Distribution of Sharpe ratios across 1000 worthless strategies, and the winner's equity curve](examples/figures/false_discovery.png)

---

## Install

```bash
pip install sharpecheck
```

## Use

The one call that matters. Pass **every configuration you tested**, not just the
ones that survived — the trial count is the input that drives the whole
correction:

```python
import sharpecheck as sc

verdict = sc.audit(trial_returns, periods_per_year=252)   # (n_obs, n_trials)
print(verdict)
print(verdict.passes)        # False unless every check clears
```

Or reach for the pieces individually:

```python
# How good does the best of N worthless strategies look?
sc.expected_max_sharpe(n_trials=1000, sr_variance=0.01)

# Deflate a Sharpe ratio for selection, track length and non-normality.
sc.deflated_sharpe_ratio(observed_sr=0.09, sr_variance=0.01,
                         n_trials=1000, n_obs=1260, skew=-0.4, kurtosis=6.0)

# Probability the in-sample winner is noise.
sc.cscv(trial_returns, n_partitions=16).pbo

# Years of data the claim needs before it can mean anything.
sc.minimum_backtest_length(n_trials=1000, target_annual_sr=1.5)

# Multiple-testing discount from a different lineage.
sc.sharpe_haircut(observed_sr=1.5, n_obs=5, n_tests=1000, method="bhy")

# Cross-validation that does not leak through overlapping labels.
for train, test in sc.PurgedKFold(n_splits=5, embargo_pct=0.01).split(label_end_times):
    ...
```

---

## What each tool does

### Deflated Sharpe Ratio

The Probabilistic Sharpe Ratio asks whether a track record beats a benchmark,
accounting for its length, skewness and kurtosis. Its weakness is that the
benchmark is usually set to zero, which ignores how the strategy was chosen.

The DSR replaces that benchmark with the Sharpe ratio you would *expect* from
the best of `N` trials under a null of no skill, derived from the Gumbel limit
of the maximum of `N` draws:

<!-- E[max SR] = sqrt(V) * ( (1-g)*Phi^-1(1 - 1/N) + g*Phi^-1(1 - 1/(N*e)) ) -->

```
E[max SR] ≈ √V · [ (1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) ]
```

where `γ` is the Euler–Mascheroni constant and `V` is the variance of Sharpe
ratios **across** trials. Deflating against this number rather than zero is the
entire idea.

### Probability of Backtest Overfitting (CSCV)

Split the timeline into blocks, take every symmetric half as in-sample, pick the
strategy that wins in-sample, and see where it ranks out-of-sample. If your
selection process has skill the winner keeps winning; if it is fitting noise it
lands below the median about half the time. PBO is that fraction.

Using every symmetric partition rather than one train/test cut means the answer
does not depend on where you happened to make the split.

### Minimum backtest length

Inverts the question: given `N` trials, how many years of data do you need before
an annualised Sharpe of `SR` stops being explicable by search alone?

| Trials | Years needed for SR = 1.0 |
|---:|---:|
| 10 | 2.5 |
| 100 | 6.4 |
| 1,000 | 10.6 |
| 10,000 | 14.9 |

Two years of daily data and a few hundred parameter sweeps will manufacture a
Sharpe ratio of 1 with nothing present.

### Sharpe ratio haircut

A separate lineage (Harvey & Liu) that adjusts the observed p-value for the
number of tests, then scales the Sharpe ratio by the fraction of the
t-statistic that survives. On the demo above, a Bonferroni correction over
1,000 tests takes an observed 1.518 down to **0.181 — an 88% haircut**.

### Purged cross-validation

Standard k-fold is invalid when labels overlap in time: a training label built
from a window that reaches into the test period has seen the answer.
`PurgedKFold` drops those observations and can embargo a buffer after each test
fold. `CombinatorialPurgedCV` produces many out-of-sample paths instead of one,
which is what the PBO calculation needs.

---

## An honest caveat about PBO

A single PBO estimate is noisier than three decimal places suggest. The
`C(S, S/2)` splits come from one return matrix and overlap heavily, so they are
not independent evaluations.

Measured across **independent** matrices of pure noise the estimator is
correctly centred on 0.5 — but individual matrices in that experiment ranged
from **0.27 to 0.77**. That is why the demo above shows PBO passing on a matrix
we know to be worthless: a single draw landed low. The DSR caught it; PBO, on
that particular sample, did not.

Read a single value as one draw from a wide distribution — "probably overfit",
not a precise percentage — and prefer PBO computed over several independent
samples where you can get them. The test suite asserts the mean over sixteen
matrices, not any individual value, because that is the claim the method
actually supports.

---

## Scope

`sharpecheck` judges *statistics*, not strategies. It takes return series and
tells you whether the performance survives its own selection process. It does
not know what you traded, contains no signals, and will not help you find one.

It also cannot rescue a bad experiment. If your trial count is understated — and
it usually is, because every abandoned parameter sweep counts — every number
here is optimistic. The honest input is the total number of configurations you
ever evaluated, not the number you wrote down.

---

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

49 tests covering the statistical properties, not just the code paths: that the
Gumbel approximation matches a brute-force simulated maximum, that CSCV is
centred on 0.5 for noise across independent samples, that purging leaves no
train label overlapping a test window, that a genuine untested edge still
passes, and that a selection from a thousand coin flips does not.

---

## References

- Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk* 15(2), 3–44.
- Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management* 40(5), 94–107.
- Bailey, D. H., Borwein, J. M., López de Prado, M. & Zhu, Q. J. (2014). Pseudo-Mathematics and Financial Charlatanism. *Notices of the AMS* 61(5), 458–471.
- Bailey, D. H., Borwein, J. M., López de Prado, M. & Zhu, Q. J. (2017). The Probability of Backtest Overfitting. *Journal of Computational Finance* 20(4), 39–69.
- Harvey, C. R. & Liu, Y. (2015). Backtesting. *Journal of Portfolio Management* 42(1), 13–28.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*, ch. 7 & 11.

## License

MIT
