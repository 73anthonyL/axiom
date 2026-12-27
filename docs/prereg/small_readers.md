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
