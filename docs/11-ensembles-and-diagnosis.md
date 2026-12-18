# Lesson 11 — Ensembles and diagnosis

Code: `rank_ensemble` in `examples/benchmark.py`, `per_kind_recall` in `src/adlab/evaluate.py`

## 11.1 Why ensemble: the per-type table

Per-fault-type event recall (benchmark, full run, 2-of-3 debounce):

These rows come from a seeded run of `examples/benchmark.py`; rerun it to reproduce them.

| Detector | spike | level_shift | drift | stuck | noise_burst | correlation |
|---|---|---|---|---|---|---|
| zscore (global) | 0.00 | 0.00 | 0.00 | 0.17 | 0.00 | 0.00 |
| stuck detector | 0.00 | 0.00 | 0.00 | **1.00** | 0.00 | 0.00 |
| PCA SPE | 0.00 | 0.29 | 0.50 | 0.17 | 0.43 | 0.29 |
| residual (ridge) | 0.86 | 0.86 | **1.00** | 0.50 | 0.86 | 0.86 |
| residual + CUSUM | 0.43 | 0.86 | 0.83 | 0.67 | 0.14 | 0.86 |
| matrix profile | 0.00 | 0.00 | 0.00 | **1.00** | 0.00 | 0.00 |
| **ENSEMBLE** | 0.43 | 0.86 | 0.83 | **1.00** | 0.14 | 0.86 |

No detector wins every column; each column has a specialist. Lesson 2's taxonomy predicted
this: point → statistics, contextual → residual/multivariate, collective → windowed tests.
Covering the columns is not the same as beating a single detector, though; 11.3 shows this
ensemble does not.

## 11.2 Putting scores on one scale

Raw scores are incomparable (χ² values, path-length scores, log-std …). Map each through its
**empirical CDF on clean calibration data**, i.e. to a p-value:

$$p_m(x) = 1 - \hat F_m\big(s_m(x)\big) \qquad \text{tail score } = -\log_{10} p_m(x)$$

Tail score 3 means "only 1 in 1,000 clean samples scored this high" — for *any* detector.
z-normalising scores instead fails because score distributions are skewed and heavy-tailed.

## 11.3 Combination rules

| Rule | Formula | Behaviour |
|---|---|---|
| **max** (used here) | $\max_m -\log_{10}p_m$ | fires if *any* specialist is confident — right for complementary detectors |
| Bonferroni on max | alarm if $\min_m p_m < \alpha/K$ | keeps the family-wise false-alarm rate at $\alpha$ |
| Fisher | $-2\sum_m \ln p_m \sim \chi^2_{2K}$ | pools weak evidence; assumes independence (detectors on the same data are not) |
| mean / vote | average tail scores, or $k$-of-$K$ | robust, but dilutes specialists |

**The false-alarm price.** Taking the max over members means any one member's extreme score
fires the ensemble, so it inherits every member's false alarms. The code calibrates the *combined* score on clean data, and the
ensemble still raises more false alarms than any one of its members:

| Detector | Event recall | FA / 10k |
|---|---|---|
| residual + CUSUM | 0.62 | 1.71 |
| PCA SPE | 0.28 | 0.00 |
| stuck detector | 0.15 | 0.85 |
| z-score (global) | 0.03 | 3.13 |
| **ENSEMBLE** | 0.68 | 3.98 |
| residual (ridge) (lesson 7) | 0.82 | 1.14 |

**The honest result: this ensemble is not worth using.** It catches more events than any of its
members, but it pays with more false alarms than any of them. The plain residual model of
lesson 7, which is not a member, beats it on both columns. The z-score member shows the problem:
on its own it catches 3% of faults and raises 3.13 false alarms per 10k samples.

What would likely fix it (not tried here):

- use the residual model itself, the best single detector, as a member;
- drop members that bring false alarms but few catches (z-score here);
- keep a member only if the per-type table shows it catches what the others miss. The stuck
  detector earns its place (stuck: 1.00 against 0.50 for the residual model).

Whatever you change, keep the rule: an ensemble ships only if it beats its best single detector.

## 11.4 Choosing members

Not the individually best four — the four that **cover the columns**: a set-cover problem over
fault types. Coverage is needed but not enough: each member also brings its false alarms (11.3).
Here: residual + CUSUM (contextual, persistent), PCA SPE (relationships, noise),
stuck detector (collective), z-score (gross point faults). Stacking (learning combination weights)
needs labels; with only synthetic labels it overfits the injector — prefer simple rules.

## 11.5 Diagnosis: from "anomaly" to "what and where"

An alarm without an explanation gets ignored. Every alarm should carry:

- **which detector(s)** fired → *type* of fault
- **which sensor** — argmax residual (lesson 7) or SPE contributions (lesson 4)
- **magnitude** in σ, onset time, duration

Fault-signature table (the start of a rule-based diagnoser):

| Signature | Likely meaning |
|---|---|
| stuck detector on sensor *j* | dead sensor / frozen channel *j* |
| residual CUSUM rising slowly on *j*, others quiet | drift / fouling / calibration creep on *j* |
| large residual on *j* only, sudden | level shift, partial blockage, or recalibration on *j* |
| SPE high, residual on EGT only | EGT decoupled from speed — thermal fault or EGT sensor |
| all residuals moderately up together | faulty *input* sensor (e.g. speed) or unseen operating condition |
| T² high, SPE low | consistent but extreme operation — out of envelope, possibly healthy |

Over time, operator-confirmed alarms turn this table into labelled data for a supervised classifier.

## Check yourself

1. Why is z-normalising raw scores a poor way to combine detectors?
2. Two detectors with 0.8 FA/10k each, OR-ed, no recalibration. Roughly what FA rate?
3. Which two detectors would you pick if limited to two, and why?
