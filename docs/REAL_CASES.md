# Real published scores

Nothing here was planted. All of it is exploratory. 2026-12-26.

## The sample

150 scikit-learn runs that 22 strangers uploaded to OpenML between 2016 and 2025, on small complete
numeric datasets, at most one per model and dataset. OpenML stores the settings, the cross-validation
folds, and in most cases every prediction, so a run can be redone without running anyone's code.
Scripts: `explore/openml_redo.py`, `explore/openml_count.py`, `explore/openml_segment.py`.

| Outcome | Runs |
|---|---|
| My first run gives exactly the published score | 70 |
| Differs, but within what the random seed produces | 58 |
| Differs by more than that | 16 |
| Could not be run: settings that scikit-learn 1.10 no longer accepts | 6 |

15 of the 16 differ by 1 point or less. I have not explained them one by one. Several are a few rows
on methods with no randomness, which fits changes in scikit-learn since then, but that is a guess.

## The one large miss: a decision tree on `segment`

Published 92.2%, mine 96.6%, with every recorded setting followed. **The published score is right and
my setup was wrong.**

- The dataset's record (40984) says to ignore three columns. The per-column flags mark only the first.
- scikit-learn's loader goes by the flags, so it returns `region.centroid.row`, the position of the
  sample in the photograph, which the dataset's author says does not belong in the task.
- Without that column, all three plain models from the same uploader reproduce.

| Published run | Published | As loaded | Without the column | Same prediction, row by row |
|---|---|---|---|---|
| Random forest, 10560075 | 93.2% | 97.1% | 93.0% | 94.7% to 95.8% |
| Decision tree, 10560076 | 92.2% | 96.6% | 92.1% | 93.3% to 97.8% |
| SVC, 10560077 | 88.0% | 82.6% | 88.1% | 87.6% to 99.6% |

The extra column raises two scores and lowers the third, so no single adjustment would have hidden it.

I checked 962 OpenML datasets for the same disagreement. 89 have columns to ignore, 5 of those have
more than one, and 2 are not fully flagged: `segment` (40984) and `wave_energy` (44975).
Nothing has been reported to OpenML or scikit-learn.

## What it shows

Reading the code would not have found this, and rerunning gave a steady, wrong 96.6%. The audit in
`src/axiom/audit.py` would not have found it either, because both files had the same extra column.
What found it was comparing row-by-row predictions and testing repairs until one restored the
published score. A diagnosis of CLAIM should therefore be read as "nothing I checked explains this",
never as proof that a number is false.
