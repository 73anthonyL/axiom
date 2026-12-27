# Third exam: mistakes whose fix the readers cannot have seen

STATUS: DRAFT until the tag `fresh-exam-frozen` exists. After that tag nothing above the line
"Results" changes. `src/` is the same as at `final-exam-graded`.

## Question

In the second exam the readers knew every project they were asked about, and often remembered the right
code. Does the tool do as well when they cannot?

## What is different from the second exam

- **Every fix is dated between 2026-11-11 and 2026-12-25, and the right code was not found in the file's
  history before that** (`bugs/human/FRESH.md`, rule 5; the checks are under `new_after_2026_11` in
  `bugs/human/fresh.json`). The readers' stated knowledge ends in October 2026. If a reader remembers one
  of these projects, it remembers the version with the mistake.
- Twelve new readers with three or four programs each. As before, two readers share each program, one with
  the fixed and one with the broken version, and no reader gets two programs from one project.
- Nobody is asked what they remember. The dates take the place of that question.
- The trained rival learns from the cases of both earlier exams.

Everything else is as in `human_mistakes.md`: LLM agents collected the mistakes, other agents who saw
only the fixed version wrote the papers, the readers use the same `src/axiom/reader_prompt.md`, the four
kinds of case are built on the same seven datasets by the same rules, weak faults, crashes and programs
that never miss are dropped by the same rules, and each step runs once.

## Material

23 mistakes from nine open-source projects: aeon 6, causalml 3, fairlearn 3, pyod 3, ngboost 2, skrub 2,
tslearn 2, FLAML 1, river 1. `bugs/human/fresh.json` gives the commit, the date and what was wrong;
`bugs/human/REJECTED_FRESH.md` lists what was turned down. The builders delivered 24. I removed one before
the freeze, because the second exam had already used the same fix (MLAlgorithms, PCA). Fingerprints of the
23 folders are in `fresh_mistakes_seal.txt`.

## Outcome

Primary: balanced score over SETUP, LUCK and CLAIM, `triage` minus `16 runs, trained`, with a 95%
interval that resamples whole programs.

| Result | Condition |
|---|---|
| SUPPORTED | the interval is entirely above zero, and `triage` recognises at least 80% of false claims |
| NOT SUPPORTED | anything else |

Secondary:

- Mistakes found by reading, out of 23, checked by hand against the project's own fix. This is the number
  to compare with the 26 of 26 of the second exam.
- Findings in the 23 fixed versions, each checked by hand. All are listed.
- True claims accused, by each method.
- The primary outcome with whole projects resampled.
- The primary outcome without the three programs whose settings were changed because the mistake first
  moved the score too little.

If a reader's log shows that it opened anything outside its folder and the instructions, or searched the
web, that is reported and the primary outcome is also given without its programs.

## Known weaknesses, stated in advance

- "Cannot have seen" rests on the dates and on the model's stated knowledge limit. A bug report, a fork or a
  discussion could describe the same mistake before November. The *method* can be remembered too: a
  reader who knows how k-Shape works needs no memory of tslearn.
- In one project the right formula exists elsewhere: aeon's file with the wrong quantile rule
  (`dyadic_interval_quartiles`) also has another function that does it correctly since 2023. In pyod, sister
  models of the two repaired ones had once been right.
- The mistakes are not 23 different ideas. Three (fairlearn) are unsigned labels that wrap around, a fourth
  (`empirical_tail_scores`) is the same with features, and two (`sfa_histogram_ridge`,
  `temporal_dictionary_knn`) are one mistake in two files.
- The effects are small in many programs, so more cases will be dropped as weak than in the second exam. In
  several programs the mistake raises the score.
- Three programs had their settings changed once because the first ones did not show the mistake:
  `temporal_dictionary_knn`, `stl_components_knn`, `lagged_component_forecaster`. In
  `second_moment_boosting` the number of trees was lowered for speed after a score was seen. For several
  others the builders knew where the mistake acts and chose settings that reach it, without seeing a score.
- Each paper was written from the fixed code and states nearly everything, so it contradicts the
  mistake more plainly than a real paper would.
- Many of the methods were not made for tables. The builders wrapped a classifier around them in
  `pipeline.py`, and in some programs replaced pandas by numpy.
- I have read the fixes. The readers have not. No case of this exam has been built or judged.

## Prediction by the assistant that built this

Written before the freeze.

- `triage` scores 0.92 and `16 runs, trained` 0.79. The difference is +0.13, and I give 85% to SUPPORTED.
- Readers find 19 of the 23 mistakes, fewer than the 26 of 26 before, because these are subtler and cannot
  be remembered. They flag something in 4 of the 23 fixed versions.
- True claims accused: 4% by `triage`, 8% by the trained rival.
- Most likely to be missed: `sfa_histogram_ridge` and `temporal_dictionary_knn`, whose papers do not
  mention the point at all, `cauchy_naive_bayes` and `instrumental_effect_learner`.

## Commands

    python bugs/human/round.py pack bugs/rounds/N PACKS results/roundN/key.json
    python bugs/human/round.py cases bugs/rounds/N results/roundN/cases.jsonl
    python -m axiom.exam judge bugs/rounds/N results/roundN/cases.jsonl results/roundN/key.json \
        results/roundN/readers results/roundN/judged.jsonl --faults bugs/data_faults_dev.py
    python -m axiom.grade results/roundN/judged.jsonl --out results/roundN/grade.json --train \
        results/cases/*.jsonl results/roundF/cases.jsonl results/roundH/cases.jsonl
    python bugs/human/report.py results/roundN/judged.jsonl results/roundN/report.json --train (same)

Each runs once. If a command fails for a reason outside the method, such as a full disk, it is run
again unchanged and the failure is noted under "Results". The readers' answers are committed before
`judge` runs.

---

# Results

Run once, on 2026-12-26 and on a Mac. `src/` is unchanged since the first exam, the fingerprints matched
before judging, and no command was repeated.

## Primary outcome: SUPPORTED

216 cases, 23 programs from nine projects, 7 datasets.

| Method | Score | 95% interval | True claims accused |
|---|---|---|---|
| `triage` | **97.9%** | 94.1 to 100 | **2 of 78 (2.6%)** |
| reader's word alone | 97.9% | 94.1 to 100 | 2 of 78 (2.6%) |
| `16 runs, trained` | 76.2% | 69.1 to 83.1 | 15 of 78 (19.2%) |
| `8 reruns, rule` | 66.2% | 65.2 to 66.7 | 42 of 78 (53.8%) |

`triage` minus `16 runs, trained`: **+21.8 points (14.0 to 29.4)**. On Linux the trained rival scores 1.6
points more, so there it is +20.2 (12.7 to 27.6). False claims recognised: 68 of 69.

| Secondary | Result |
|---|---|
| Mistakes found by reading, checked by hand against the project's fix | **21 of 23** |
| Findings in the 23 fixed versions | 0 |
| Mistake named as the cause (`BUG`) | 40 of 42 |
| Both wrong: code broken and claim false | 69 of 69 (`16 runs, trained` 40, reader's word alone 6) |
| Whole projects resampled | +21.8 (12.9 to 30.9) |
| Without the 3 programs whose settings were changed | +23.9 (16.6 to 31.6) |

**Dropped, by the rules set beforehand:** 27 mistakes too weak to matter on that dataset and 33 first runs
that never missed. Nothing crashed. Six programs have no case where the mistake alone is the cause:
`interval_slopes_logistic`, `random_search_exponents`, `second_moment_boosting`, `sfa_histogram_ridge`,
`stl_components_knn`, `unit_selection_payoff_classifier`.

**The two mistakes missed** are the same one in two files (`sfa_histogram_ridge`, `temporal_dictionary_knn`):
a Fourier value that should be exactly zero is rounding noise, and the code then sorts by its sign. The
paper says nothing about rounding there. Missing it caused both false accusations (`temporal_dictionary_knn`
on eeg_eye and wine_red). The third wrong verdict is a false claim called luck (`kernel_density_classes`
on mfeat_zernike).

## What this does and does not show

- **Memory of the fix is not needed.** The lead did not shrink (+21.8, against +19.1 in the second exam), on
  mistakes whose fix is newer than the readers' stated knowledge.
- **On the main score the tool's own checks added nothing here.** The reader's word alone scores the same,
  because no reader raised a false alarm. Running the repairs matters when the code is broken *and* the
  claim is false: 69 of 69 against 6 of 69. In the first exam, where the readers did raise false alarms, the
  checks also raised the main score by 9 points.
- 21 of 23 is not measurably worse than the 26 of 26 of the second exam. The samples are too small to say.
- Six of the mistakes entered their project in 2025 or 2026 (`isolation_forest_per_class`,
  `kshape_per_class`, `random_search_exponents`, `row_subsample_learner`, `stl_components_knn`,
  `temporal_dictionary_knn`). I cannot tell whether a person or an LLM wrote those lines.
- The papers are still more complete than real ones, and the programs short.

## My prediction against the result

| | Predicted | Result |
|---|---|---|
| `triage` / `16 runs, trained` | 0.92 / 0.79 | 0.979 / 0.762 |
| Mistakes found | 19 of 23 | 21 of 23 |
| Fixed versions flagged | 4 | 0 |
| True claims accused, `triage` / rival | 4% / 8% | 2.6% / 19.2% |

Of the four I named as likely to be missed, two were (`sfa_histogram_ridge`, `temporal_dictionary_knn`) and
two were found (`cauchy_naive_bayes`, `instrumental_effect_learner`).

## Notes on the procedure

- Each reader opened only its own folder and the instructions, and none used the web (checked in the
  twelve logs).
- While checking its own files, one of the three builders briefly saw part of another agent's brief. That
  was before the freeze and did not involve a reader.
