# Second exam: mistakes that people made

STATUS: DRAFT until the tag `human-exam-frozen` exists. After that tag nothing above the line
"Results" changes. `src/` is the same as at `final-exam-graded`.

## Question

The first exam used mistakes that LLMs wrote on request, and LLMs found all of them. Does the same
tool, unchanged, do as well on mistakes that people made by accident and later fixed?

## Material

- **26 mistakes from the git history of eight open-source projects.** `bugs/human/cases.json` gives the
  project, the commit that fixed each one, and what was wrong. Three LLM agents collected them
  following `bugs/human/BUILDER.md`. A mistake qualifies if a person made it by accident, it is silent,
  it contradicts the method the code claims to implement, and it moves the score on at least 2 of 6
  practice datasets. The agents were told not to judge how hard a mistake is to find.
  `bugs/human/REJECTED.md` lists what they turned down and why.
- **Two versions of each program:** just after the fix, and the same with only the mistake put back.
  `pipeline.py`, which feeds the data in, was written by the agents and is the same in both.
- **Papers:** written by four other LLM agents who saw only the fixed version and followed
  `bugs/human/DESCRIBER.md`. They did not know that a broken version exists.
- **Readers:** ten new LLM agents with the same `src/axiom/reader_prompt.md` as before. Two share each
  program: one gets the fixed version, the other the broken one. No reader gets two programs from one
  project, because those share files and comparing them would show the mistake. So each reads five or
  six programs, where the first exam's readers had twelve.
- **Datasets:** the seven of the first exam, three per program. The tool was not changed after that
  exam, so nothing was fitted to them.

Fingerprints of all 26 folders are in `human_mistakes_seal.txt`. The three programs from numpy-ml are
under the GPL and are not included in this repository.

## Cases, methods and outcome

As in `final_exam.md`, with four kinds of case: the mistake, an unlucky first run, a false claim, and a
mistake with a false claim (reported apart). No omitted settings and no damaged data, because those
would have to be invented. Weak faults, crashes and programs that never miss are dropped by the same
rules as before. The trained rival also learns from the cases of the first exam.

Primary outcome: balanced score over SETUP, LUCK and CLAIM, `triage` minus `16 runs, trained`, with a
95% interval that resamples whole programs.

| Result | Condition |
|---|---|
| SUPPORTED | the interval is entirely above zero, and `triage` recognises at least 80% of false claims |
| NOT SUPPORTED | anything else |

## Secondary outcomes

- Mistakes found by reading, out of 26, checked by hand against the project's own fix.
- Findings in the 26 fixed versions, each checked by hand. Some of these programs have other mistakes
  that the project fixed later or never, so a finding here can be right. All are listed.
- True claims accused, by each method.
- The primary outcome with whole projects resampled instead of programs, because mistakes from one
  project are alike.
- The primary outcome without the programs whose fix a reader says it remembered.

## Known weaknesses, stated in advance

- **The readers may have seen these projects in training, fixes included.** After answering, each reader
  is asked which programs it recognised and which fixes it remembered. That is a self-report.
- Each paper was written from the fixed code and states nearly everything, so it contradicts the
  mistake more plainly than a real paper would.
- The builders chose the settings in `pipeline.py`. For eight mistakes they tried several and saw
  the scores (`edits` in `cases.json`).
- 16 of the 26 mistakes come from teaching projects written mostly by one person.
- Two programs share one fixing commit (`sinusoid_logistic_regression_1` and `_2`).
- I have read the fixes, because I chose the projects. I replaced one collected case before the freeze
  (`polynomial_regression_gd`, whose fix also redesigned the function) with another fix from the same
  project (`linear_regression_gd`), before any reader ran.
- The trial of this round's scripts used `linear_regression_gd` and `random_forest` on three practice
  datasets, with an empty reading. No case of this exam has been built or judged.

## Prediction by the assistant that built this

Written before the freeze.

- `triage` scores 0.90 and `16 runs, trained` 0.78. The difference is +0.12, and I give 80% to
  SUPPORTED.
- Readers find 22 of the 26 mistakes. They flag something in 6 of the 26 fixed versions, and about half
  of those findings are real.
- True claims accused: 6% by `triage`, 15% by the trained rival.
- Most likely to be missed: `random_forest`, `borderline_smote2` and `balanced_random_forest`, because
  the mistake sits in how several functions work together.

## Commands

    python bugs/human/round.py pack bugs/rounds/H PACKS data/roundH/key.json
    python bugs/human/round.py cases bugs/rounds/H data/roundH/cases.jsonl
    python -m axiom.exam judge bugs/rounds/H data/roundH/cases.jsonl data/roundH/key.json \
        results/roundH/readers data/roundH/judged.jsonl --faults bugs/data_faults_dev.py
    python -m axiom.grade data/roundH/judged.jsonl --out results/roundH/grade.json --train \
        results/cases/*.jsonl results/roundF/cases.jsonl
    python bugs/human/report.py data/roundH/judged.jsonl results/roundH/report.json --train (same)

Each runs once. If a command fails for a reason outside the method, such as a full disk, it is run
again unchanged and the failure is noted under "Results". The readers' answers are committed before
`judge` runs. Afterwards I check in the readers' logs that they opened nothing outside their folders.

---

# Results

Run once, on 2026-12-26 and on a Mac. `src/` is unchanged since the first exam, the fingerprints matched
before judging, and no command was repeated.

## Primary outcome: SUPPORTED, but read the next section

255 cases, 26 programs, 7 datasets.

| Method | Score | 95% interval | True claims accused |
|---|---|---|---|
| `triage` | **97.4%** | 94.8 to 99.6 | **1 of 103 (1.0%)** |
| reader's word alone | 93.5% | 89.6 to 97.2 | 1 of 103 (1.0%) |
| `16 runs, trained` | 78.4% | 71.3 to 84.7 | 7 of 103 (6.8%) |
| `8 reruns, rule` | 65.7% | 64.2 to 66.7 | 36 of 103 (35.0%) |

`triage` minus `16 runs, trained`: **+19.1 points (12.6 to 26.0)**. On Linux the trained rival scores 0.5
points more, so there it is +18.6 (12.1 to 25.8). False claims recognised: 75 of 76.

| Secondary | Result |
|---|---|
| Mistakes found by reading, checked by hand against the project's fix | 26 of 26 |
| Findings in the 26 fixed versions | 0 |
| Mistake named as the cause (`BUG`) | 40 of 42 |
| Both wrong: code broken and claim false | 74 of 76 (`16 runs, trained`: 37 of 76) |
| Whole projects resampled | +19.1 (14.9 to 22.8) |
| Without the 9 programs whose bug or fix was remembered and the 4 unknown | +15.4 (6.7 to 25.5) |

**Dropped, by the rules set beforehand:** 34 mistakes too weak to matter on that dataset, 15 first runs that
never missed, and 8 cases where the fixed program itself crashes (`decision_tree` on eeg_eye, `lmnn` on
wine_red). Six programs have no case where the mistake alone is the cause.

**Wrong verdicts, all six:** `rusboost` on mfeat_zernike and `single_best` on qsar_biodeg (a mistake called
luck: the broken code agreed with the claim within its noise), `l1_logistic_regression` on wall_robot (a
true claim called false), `recurrent_network` on wall_robot (a false claim called luck), and
`balanced_random_forest` on gesture and `logistic_regression_gd` on mfeat_zernike (both wrong, called
luck).

## My prediction against the result

I expected 0.90 against 0.78, 22 of 26 mistakes found, and 6 fixed programs flagged. The rival did as I
expected. The readers did better: they missed nothing and flagged nothing that was right.

## Written after the readers answered and before anything was judged

- Each reader opened only its own folder and the instructions (checked in the ten logs).
- **The readers knew these projects.** Eight of the ten answered the question about memory. They named the
  right project for all 42 programs they had read. Two replies (readers 4 and 8) were stopped by a safety
  check in the reader's own model, and I did not ask again.
- Of the 26 broken programs, the reader remembered the bug or its fix, at least vaguely, for 9. For
  12 more it remembered only what the right code looks like. For 1 it remembered neither, and for
  4 the reply is missing. The sorting is mine, from their words (`results/roundH/memory.json`,
  `results/roundH/recognised/`).
- So whatever the score is, this exam cannot separate finding a mistake from remembering the project.
  The check "without remembered fixes" leaves out the 9 programs and the 4 unknown ones. It does not
  remove the memory of the right code, so it is a weak check.
