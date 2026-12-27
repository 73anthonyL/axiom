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
