# Anomaly Detection Lab

Unsupervised anomaly detection for multivariate sensor time series, taught from first
principles. Every benchmarked algorithm is implemented from scratch in NumPy, derived in the
notes, checked against a reference implementation, and benchmarked on the same data with the same
metrics.

## At a glance

- **Goal:** catch faults in multivariate sensor data that stay inside each sensor's fixed limits.
  It is for engineers who watch machine sensors and need to catch the faults a limit alarm misses.
- **Result:** a ridge residual model catches 82% of injected faults at 1.14 false alarms per 10k
  samples. The same Isolation Forest catches 0% on raw sensors and 82% on residuals. Measured on
  simulated data, one seed, 20 test runs with 40 injected faults, with the alarm threshold set at
  a 0.1% false-alarm budget on separate fault-free runs.
- **Conclusion:** representation beats algorithm: what you feed a detector matters more than
  which detector it is. Limits: the data is simulated, there is one seed, and the four-detector
  ensemble does worse than the plain residual model (lesson 11).
- **Status:** finished for simulated data. Next: real public data (SKAB) and 10 seeds.

No real data needed: a physics-style simulator generates correlated engine-like sensors and
injects six kinds of fault whose labels are used **only** for scoring.

![A simulated temperature fault stays inside the sensor's normal range, but the residual score crosses its alarm threshold for the length of the fault](docs/img/how-it-works.png)

## Lessons

| # | Lesson | Code |
|---|---|---|
| 1 | [The problem, and how a top ML engineer thinks](docs/01-the-problem.md) | none |
| 2 | [Time-series foundations](docs/02-time-series-foundations.md) | `data.py` |
| 3 | [Statistical baselines: z, MAD, EWMA, CUSUM](docs/03-statistical-detectors.md) | `stats.py` |
| 4 | [Multivariate: Mahalanobis, PCA, T², SPE](docs/04-multivariate-pca.md) | `pca.py` |
| 5 | [Isolation Forest](docs/05-isolation-forest.md) | `iforest.py` |
| 6 | [kNN, LOF; One-Class SVM: explained, not implemented](docs/06-distance-density-ocsvm.md) | `neighbors.py` (kNN, LOF) |
| 7 | [Residual models (virtual sensors)](docs/07-residual-models.md) | `residual.py` |
| 8 | [Matrix Profile and change points](docs/08-matrix-profile-changepoint.md) | `matrix_profile.py`, `changepoint.py` |
| 9 | [Autoencoders](docs/09-autoencoders.md) | `autoencoder.py` |
| 10 | [Thresholds and evaluation](docs/10-thresholds-and-evaluation.md) | `threshold.py`, `evaluate.py` |
| 11 | [Ensembles and diagnosis](docs/11-ensembles-and-diagnosis.md) | `examples/benchmark.py` |
| 12 | [Production, drift, forecasting](docs/12-production-and-forecasting.md) | none |

## Headline result

`python examples/benchmark.py` (20 test runs, 40 injected events, seed 7, threshold at a 0.1%
false-alarm budget on separate clean runs, 2-of-3 debounce):

| Detector | Event recall | False alarms / 10k samples |
|---|---|---|
| z-score (global) | 3% | 3.13 |
| Isolation Forest (raw sensors) | 0% | 0.00 |
| PCA SPE | 28% | 0.00 |
| Autoencoder | 50% | 1.71 |
| **Residual model (ridge + lags)** | **82%** | **1.14** |
| Isolation Forest *on residuals* | 82% | 3.41 |
| Ensemble (residual+CUSUM, SPE, stuck, z) | 68% | 3.98 |

The same Isolation Forest goes from 0% to 82% when fed residuals instead of raw values:
**representation beats algorithm**.

The ensemble does worse than the plain residual model. It takes the max over its members, so
every member's false alarms become its own. Lesson 11 has the numbers and what would fix it.

![Bar charts of event recall and false alarms for seven detectors: the residual model catches 82% of faults at 1.14 false alarms per 10k samples](docs/img/results.png)

Both pictures are drawn by `python examples/plot.py` from a fresh run. The data is simulated and the
benchmark uses one seed, so read the ranking as a lesson, not as a promise about real sensors.

### Limits

These are known and planned for a later rework with several seeds.

- **One seed.** Another seed could change the ranking.
- **Thin calibration.** The threshold comes from 6 clean runs x 2000 = 12,000 samples at a 0.1%
  budget, so it rests on the top 12 samples. The code's own rule (`quantile_threshold`) asks for
  about 10/alpha = 10,000. That is only just met, so the false-alarm column is noisy.
- **Early alarms count as catches.** An alarm episode that starts before an event and runs into
  it is scored as a catch with delay 0, not as a false alarm.

## Quick start

```bash
pip install -e ".[dev]"          # numpy, scipy (+ pytest, scikit-learn, matplotlib for dev)
python -m pytest -q              # 27 tests: algorithms vs sklearn, and the lessons vs the benchmark (1-2 min)
python -m pytest -q -m "not slow"   # just the fast ones (skips the benchmark re-run)
python examples/benchmark.py     # the full run behind every table (~1 min)
python examples/benchmark.py --fast
python examples/benchmark.py --fast --no-debounce
```

## Layout

```
src/adlab/        from-scratch implementations (one algorithm family per file)
docs/             the 12 lessons, with derivations
examples/         benchmark.py — every detector, same harness
tests/            correctness tests against reference implementations
```
