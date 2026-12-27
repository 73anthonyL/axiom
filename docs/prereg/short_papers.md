# Stress test: the third exam with short papers

STATUS: DRAFT until the tag `short-papers-frozen` exists. After that tag nothing above the line
"Results" changes. `src/` is the same as at `final-exam-graded`.

## Question

In all three exams the papers were written from the correct code and state nearly every step. That makes a
mistake easy to see. How much of the result is left when the paper has 70 to 100 words?

## What is different from the third exam

Only the papers and the readers. One LLM agent shortened the 23 method sections, seeing nothing but those
sections and `bugs/human/SHORTENER.md`. It did not know what they are for. Twelve new readers get the same
programs dealt in the same way. The programs, the 216 cases and their runs are those of the third exam
(`results/roundN/cases.jsonl`), so the rivals that only run code score exactly the same as before.

This is not a fourth independent exam: the programs and cases are the same, and I know how they were
answered. It measures one thing, the effect of a less complete paper.

## Outcome

Primary: how many of the 23 mistakes the readers find, checked by hand, against 21 with full papers.

| Result | Condition |
|---|---|
| HOLDS | at least 17 found, and the lead of `triage` over `16 runs, trained` has a 95% interval entirely above zero |
| DEPENDS ON THE PAPER | anything else |

Secondary: findings in the 23 fixed versions; true claims accused; false claims recognised (a short paper
leaves more settings open, and a false claim that some open setting can reach is excused as `UNSTATED`);
and mistakes named exactly (`BUG`), because the main score also counts `UNSTATED` as right when the code is
broken.

Each step runs once. The readers' answers are committed before judging, and their logs are checked as before.

## Known weaknesses, stated in advance

- The short papers are cut from the long ones by an LLM. They are not real papers, which can also be vague
  or wrong.
- The programs are still short, and each still has at most one planted mistake.

## Prediction by the assistant that built this

Written before I read any of the shortened papers.

- 18 of 23 mistakes found, 3 of 23 fixed versions flagged. I give 70% to HOLDS.
- `triage` scores 0.88, so a lead of +0.12 over the rival's 0.762.
- False claims recognised: 82%, down from 99%, mostly because of open settings.
- True claims accused: 6%, up from 2.6%.
- Newly missed: mistakes that contradict a detail and not the method, such as `sax_symbols_logistic`,
  `stl_components_knn` and `lagged_component_forecaster`.

## Commands

    python bugs/human/round.py pack bugs/rounds/N PACKS results/shortN/key.json bugs/rounds/N_short
    python -m axiom.exam judge bugs/rounds/N results/roundN/cases.jsonl results/shortN/key.json \
        results/shortN/readers results/shortN/judged.jsonl --faults bugs/data_faults_dev.py
    python -m axiom.grade results/shortN/judged.jsonl --out results/shortN/grade.json --train \
        results/cases/*.jsonl results/roundF/cases.jsonl results/roundH/cases.jsonl
    python bugs/human/report.py results/shortN/judged.jsonl results/shortN/report.json --train (same)

---

# Results

Run once, on 2026-12-26 and on a Mac. `src/` is unchanged since the first exam. No command was repeated.

## Primary outcome: HOLDS

| | Short papers | Full papers (third exam) |
|---|---|---|
| Mistakes found, checked by hand | **20 of 23** | 21 of 23 |
| Fixed versions flagged | 1 of 23 | 0 of 23 |
| `triage` | **95.0%** (91.7 to 97.8) | 97.9% |
| reader's word alone | 82.1% (75.4 to 88.4) | 97.9% |
| `16 runs, trained` (sees no paper) | 76.2% | 76.2% |
| `triage` minus `16 runs, trained` | **+18.9 (11.6 to 26.4)** | +21.8 (14.0 to 29.4) |
| True claims accused by `triage` | 2 of 78 | 2 of 78 |
| False claims recognised | 62 of 69 | 68 of 69 |
| Broken code named exactly (`BUG`) | 36 of 42 | 40 of 42 |
| Both wrong: false claim recognised | 60 of 69 | 69 of 69 |

With whole projects resampled the lead is +18.9 (9.7 to 28.4). On Linux the trained rival scores 1.6 points
more, so there the lead is +17.3 (10.1 to 24.9).

## What a short paper costs

- **One more mistake missed:** `instrumental_effect_learner`, whose short paper no longer gives the formula of
  the effect model. The two rounding mistakes were missed again.
- **More excuses.** Shorter papers leave more settings open, and 14 of the 138 cases with a false claim were
  excused because some open setting reached the number (`UNSTATED`). With full papers there were none.
- **A finding does not always lead to the right repair.** In `dyadic_interval_quartiles` the reader saw that the
  quartile rule is wrong and proposed another valid rule, not the one the authors used. The repaired program
  then missed the claim, and one true claim was called false.
- **The one flagged fixed version** (`empirical_tail_probabilities`): the reader objects that the test rows are
  pooled with the reference rows. The code does that, the full paper says so and the short one does not. I
  count it as a false alarm. Running the repair rejected it, so no verdict changed.
- **The main score hides part of the cost.** It counts `UNSTATED` as right when the code is broken, because
  both blame the setup. If only `BUG` counted there, `triage` would score 91.9%.

## What the checks add

With full papers the reader's word alone scored the same as `triage`. With short papers `triage` is 12.9
points better (6.5 to 19.3; this comparison was not registered). Readers name more open settings, and most
of those do not explain the miss. Trying them out shows that.

## My prediction against the result

| | Predicted | Result |
|---|---|---|
| Mistakes found | 18 of 23 | 20 of 23 |
| Fixed versions flagged | 3 | 1 |
| `triage` | 0.88 | 0.950 |
| False claims recognised | 82% | 90% |
| True claims accused | 6% | 2.6% |

I named three mistakes as likely to be newly missed (`sax_symbols_logistic`, `stl_components_knn`,
`lagged_component_forecaster`). All three were found: the readers knew how these methods should work.

Each reader opened only its own folder and the instructions (checked in the twelve logs).
