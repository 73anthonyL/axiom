# Can a small model with checks beat a large model without them?

STATUS: DRAFT until the tag `small-readers-frozen` exists. After that tag nothing above the line
"Results" changes. `src/` is the same as at `final-exam-graded`.

## Question

Every reader so far was Claude Opus 5.6. Its list price is $4 per million input tokens and $20 per million
output tokens. Claude Haiku 5.5 starts at $0.10 and $0.50, one fortieth of that. Is a cheap reader good enough
when its repairs are run, and does it then beat the expensive one taken at its word?

## Design

The stress test with short papers (`short_papers.md`) once more: the same 23 programs, papers, 216 cases, deal
and prompt. Only the readers change: twelve on Claude Haiku 5.5 and twelve on Claude Sonnet 5.6 ($2 and $10).
The knowledge of all three models ends before the first fix (June, October and October 2026, against
2026-11-11). Prices and dates: Anthropic's models page, 2026-12-26.

## Outcome

**Score.** The mean share of right calls over the four kinds of case: broken code, bad luck, false claim, and
broken code with a false claim. The main score of the earlier exams leaves out the fourth kind.
`bugs/human/alone.py` computes it (`four`).

**Primary:** Haiku with checks (`triage`) minus Opus taken at its word (reported mistakes only, 0.744 on these
cases), with a 95% interval that resamples whole programs.

| Result | Condition |
|---|---|
| SUPPORTED | the interval is entirely above zero |
| REFUTED | the interval is entirely below zero |
| OPEN | anything else |

**Secondary, for each model:** mistakes found out of 23 and fixed versions flagged, checked by hand; the main
score; what the checks add to the same reader; the lead over `16 runs, trained`; true claims accused.

## Known weaknesses, stated in advance

- **I chose this score knowing the results for Opus.** On the main score, Opus at its word already equals
  Opus with checks (0.949 and 0.950), so there a small model could not win by much. The main score is
  reported too.
- The programs, papers and cases are used for the third time, though never by these models.
- One run per model and program. A second run could find other mistakes.
- All three models come from one company.
- The price ratio is per token. A small model may use more or fewer tokens.

## Prediction by the assistant that built this

Written before the freeze.

| | Haiku 5.5 | Sonnet 5.6 | Opus 5.6 (known) |
|---|---|---|---|
| Mistakes found | 13 of 23 | 18 of 23 | 20 of 23 |
| Fixed versions flagged | 6 | 3 | 1 |
| Taken at its word, four kinds | 0.62 | 0.71 | 0.744 |
| With checks, four kinds | 0.82 | 0.90 | 0.930 |

I give 65% to SUPPORTED, 30% to OPEN and 5% to REFUTED.

---

# Results

Judged and graded once, on 2026-12-27. The answers were committed before judging (`3718a1d`).

**SUPPORTED: Haiku 5.5 with checks scores 0.904, Opus 5.6 taken at its word 0.744. The difference is +0.160,
95% interval +0.095 to +0.225.**

**This does not mean that the small model reads better.** The result depends on the score, as stated in
advance. On the main score of the earlier exams, which leaves out cases where the code is broken and the claim
is false, Haiku with checks is behind: 0.892 against 0.949 (-0.057, interval -0.146 to +0.029). It also accuses
more true claims, 10 of 78 against 4.

| Short papers, 216 cases | Mistakes found | Fixed versions flagged | Four kinds | Main score | Both wrong | True claims accused |
|---|---|---|---|---|---|---|
| Haiku 5.5 at its word | 15 of 23 | 5 of 23 | 0.704 | 0.851 | 18 of 69 | 9 of 78 |
| **Haiku 5.5 with checks** | | | **0.904** | 0.892 | 65 of 69 | 10 of 78 |
| Sonnet 5.6 at its word | 18 of 23 | 1 of 23 | 0.754 | 0.933 | 15 of 69 | 6 of 78 |
| **Sonnet 5.6 with checks** | | | **0.954** | 0.973 | 62 of 69 | 1 of 78 |
| Opus 5.6 at its word | 20 of 23 | 1 of 23 | 0.744 | 0.949 | 9 of 69 | 4 of 78 |
| **Opus 5.6 with checks** | | | **0.930** | 0.950 | 60 of 69 | 2 of 78 |

"At its word" counts reported mistakes only. The rows for Opus are from `short_papers.md`.

## What it shows

- **The checks add about the same to every model:** +0.20 for Haiku (0.14 to 0.26), +0.20 for Sonnet (0.15 to
  0.25) and +0.19 for Opus (0.14 to 0.22), on the four kinds.
- **With checks, the cheapest reader loses little on this score.** Haiku is 0.026 behind Opus (-0.076 to +0.022).
  On the main score it is 0.059 behind (-0.123 to 0.000). Neither comparison was registered.
- **Sonnet is at least as good as Opus here:** +0.024 (0.000 to +0.055). One run each, so I would not call it
  better.
- **Against `16 runs, trained`** (0.762 on the main score): Haiku +0.130 (0.047 to 0.223), Sonnet +0.211 (0.138 to
  0.287). On Linux this rival is 1.6 points stronger, so the leads are +0.114 (0.034 to 0.205) and +0.195
  (0.121 to 0.271).

## What the small model gets wrong

- **Old library knowledge.** On three programs Haiku "corrects" `LogisticRegression(alpha=...)`, because
  "scikit-learn has no such argument". It has one since version 1.10, equal to `1/C`. Two of its five false
  alarms are this. Running the repairs kept all five from changing a verdict.
- **Repairs that change too much.** In `empirical_tail_scores` it names the real mistake, but its repair also
  rewrites a correct step, so the score is not restored and three true claims are accused. Three programs
  cause 9 of its 10 false accusations: this one and two where it saw nothing (`bounded_group_loss_grid_search`,
  `dyadic_interval_quartiles`).
- **Missed by all three models:** `sfa_histogram_ridge` and `temporal_dictionary_knn`, the same rounding mistake
  in two files, and `instrumental_effect_learner`.

The false alarm that Sonnet and Haiku share, on `stl_components_knn`, is a fair reading: the short paper says
"period 4" for every series and dropped the exception that the full paper states. I count it as false.

## Cost

Measured from the logs at list prices, request by request (`results/small/tokens.json`), for one program:

| | Opus 5.6 | Sonnet 5.6 | Haiku 5.5 |
|---|---|---|---|
| Dollars | 0.179 | 0.058 | 0.012 |
| Cheaper than Opus | | 3 times | 15 times |

Per token, Haiku is 40 times cheaper. It loses much of that by writing twice as much and by crossing into
its higher price band in 11 of 90 requests. This includes the overhead of the agent program that the readers
ran in.

## My prediction against the result

| | Predicted | Result |
|---|---|---|
| Primary | SUPPORTED, 65% | SUPPORTED |
| Haiku: found, flagged | 13, 6 | 15, 5 |
| Sonnet: found, flagged | 18, 3 | 18, 1 |
| Haiku: at its word, with checks | 0.62, 0.82 | 0.704, 0.904 |
| Sonnet: at its word, with checks | 0.71, 0.90 | 0.754, 0.954 |

I underestimated both models, most of all what Haiku reaches with checks.

## Checks

All 24 logs show the right model. No reader opened another reader's folder or ran one of the programs. Every
edit fits its file exactly once, and no answer was malformed. I compared every reported mistake with the
real fix by hand.
