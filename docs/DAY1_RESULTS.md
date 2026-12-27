# Day 1 results

2026-12-26. Everything ran on one laptop. "Registered" means the rule was committed before the data
existed. Everything else is exploratory and needs a fresh test before it can be claimed.

## 1. Registered: choosing checks adaptively. INCONCLUSIVE

800 planted cases, 10 datasets, 8 causes, 4 extra runs each.

| Method | Cause named correctly |
|---|---|
| No extra runs | 51.4% |
| Reruns only | 55.0% |
| Best fixed checklist | 64.4% |
| Adaptive | 66.8% |

Adaptive minus checklist: +2.4 points, 95% interval -1.6 to +6.3. The bar was +5. At 6 and 8 runs
the checklist was ahead. Buying every stored check (26 runs) reached 67.7%, so the checks were the
limit, not the order they were chosen in.

## 2. Exploratory: reruns blame papers for bugs

At equal recall (90% of false claims caught, 4 runs), reruns accuse 19% of true claims and the
checklist 11%. Difference 8.7 points, 95% interval 3.1 to 14.3. More reruns barely help: 18% with
one, 17% with eight.

## 3. Exploratory: known-answer probes

Made-up inputs whose correct score is known in advance. Zero false alarms in 600 sound runs of each
probe. Seven probes cost 4.5 training runs here, and a fixed amount whatever the experiment's size.

Tested on bugs written by agents that had not seen the probes, with probes frozen beforehand:

| Blind round | Probes | Bug types caught (95%+ of cases) | True claims accused: probes / reruns / checks |
|---|---|---|---|
| 1 | 5 | 9 of 12 | 19.2% / 17.5% / 11.3% |
| 2 | 7 | 10 of 12 | 11.7% / 12.5% / 5.4% |

**The probes do not beat the statistical methods on accusations here.** Round 2, reruns minus probes:
+0.8 points, 95% interval -16 to +20.

The statistical methods depend on how large false claims are. Widening the largest inflation from 8 to
80 SD, the checks' recognition of false claims falls from 90% to 45%. The probes stay at 100%.

What escaped, and why: in every probe all columns share one scale, so `variance_scaling` only rescales
the input uniformly, and no probe input is exactly zero, so `zeros_as_missing` never fires. Round 1's three escapes led to two new probes.

## 4. Exploratory: just reading the code

The same 24 blind bugs, plus 12 sound pipelines, with names, comments and docstrings that give the
bug away removed. Each file is about 35 lines and scores exactly like its original. An LLM was given
the paper's method in words and told not to run anything.

| Method | Bugs found | False alarms | Training runs |
|---|---|---|---|
| Larger model, reading | 24 of 24 | 0 of 12 | 0 |
| Small model, reading | 23 of 24 | 0 of 12 | 0 |
| Seven probes | 22 of 24 | 0 of 12 | 4.5 per file |

**Reading beats the probes on short pipelines**, including the two bugs no probe can see. Any claim
for the probes has to come from code that is too long, or not available, to read.

One run per model. The reader comes from the same model family as the bugs' authors, was told the
intended method exactly, and saw only one bug at a time.

## Limits

Small tabular networks, one bug at a time, bugs written by language models, 24 blind bug types in
total. Round 1 bugs are development data now, and so are round 2's.
