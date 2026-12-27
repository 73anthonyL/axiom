# Day 1 kill test: is choosing checks adaptively worth it?

Written 2026-12-26, before the evaluation cases were generated.

## Question

A reproduction misses its target. Given a small budget of extra runs, does picking each check
from what has been learned so far name the cause more often than the best fixed checklist?

## Setup

- **Datasets (10):** digits, segment, satimage, vehicle, phoneme, waveform, spambase, yeast,
  pendigits, mfeat_morph. Frozen split each, at most 700 training and 600 test rows.
- **Model:** one-hidden-layer network, 30 epochs, standardised inputs.
- **Causes (8):** six planted bugs (label noise, test leakage, undertraining, missing
  normalisation, misaligned columns, wrong metric), an unlucky seed, and an inflated claim.
- **Cases:** 10 per dataset and cause, 800 in total. The claim is the mean of 5 honest seeds.
  A case is kept only if the first reproduction misses by more than max(1.5 SD, 0.6 points).
  A cell that cannot produce a miss in 60 attempts is reported and left out.
- **Checks:** rerun, shuffled labels, answer-as-feature, changed units, score on training rows
  (1 run each), doubled epochs (2 runs). A unit test of the scorer is free to every policy.
- **Diagnosis:** the same Bayesian engine for every policy. Only the choice of checks differs.
- **Held out by dataset:** each dataset is diagnosed using cases from the other nine only.

## Policies

- `free_only`: no extra runs. `reseed`: spend everything on reruns. `random`: random checks.
- `checklist`: the best fixed set of checks for that budget, found by trying every possible
  set on the training datasets. This is the baseline to beat, and it is deliberately strong.
- `adaptive`: buy the check with the highest expected information gain per run.

## Primary outcome

Share of cases whose cause is named correctly out of 8, `adaptive` minus `checklist`, at a budget
of 4 runs. If the checklist is already at 90% or more there, use the largest smaller budget where
it is not; if there is none, the test is uninformative. 95% interval from 10,000 bootstrap
draws that resample datasets, then cases.

| Result | Condition |
|---|---|
| CONTINUE | difference at least 5 points and interval above zero |
| KILL the adaptive claim | difference under 2 points, or interval entirely below 5 points |
| INCONCLUSIVE | anything else |

Secondary, descriptive only: other budgets, recall per cause, how often a true claim is called
false, calibration error, differences per dataset.

## Prediction

Adaptive ahead by about 3 points; 35% chance of CONTINUE. The checklist is tuned exhaustively
and most checks are cheap, so little may be left for adaptivity to win.

## Seen before this was written

An 80-case pilot (seed 1, not reused) was used for timing and to confirm that each fault produces
misses. It showed mean check results per cause. No policy was run on it, or on any real case.

## Known limits

One small model family, tabular data, one fault at a time, faults and severities chosen by us, and
a diagnoser that knows the list of possible causes. A CONTINUE here does not show that the method
works on real papers.
