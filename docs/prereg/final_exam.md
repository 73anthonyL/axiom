# Final exam: who is right about why a reproduction missed?

STATUS: DRAFT until the tag `final-exam-frozen` exists. After that tag, nothing under `src/` and
nothing above the line "Results" changes. The sealed test material is opened only after the tag.
Its fingerprints (`bugs/kit/seal.py`) are in `docs/prereg/final_exam_seal.txt`, committed with the tag.
The folder names, which name each method, were seen before the freeze. The contents were not.

## Question

A reproduction misses the paper's number. Does reading the code, testing each proposed repair,
auditing the data files and rerunning last name the cause more often than the best use of 16
training runs?

## Material

- **Codebases:** 12, by four LLM agents (two each from two models) who worked from
  `bugs/kit/BRIEF.md`, saw no other part of this project, and were told not to guess how their work
  would be used. Each comes in four versions: sound, one ordinary mistake, one mistake that is hard
  to spot, and one where the paper omits a setting and the code uses another reasonable value.
  Methods differ from those used in practice.
- **Data damage:** eight kinds, by a fifth agent who worked from `bugs/kit/DATA_FAULTS.md` only.
- **Datasets:** seven of the eight in `FINAL_DATASETS`. Nothing has been diagnosed on them before.
  `har` is left out because it has 561 columns and the writers were promised at most 60. That was
  decided before the freeze, from the size of the file alone.
- **Readers:** four LLM agents with `src/axiom/reader_prompt.md`. Each sees one version of every
  codebase under a neutral name, never two versions of one codebase, and may not run code.

## Cases

Three datasets per codebase, rotating. For each: both mistakes, the omitted setting, damaged data, an
unlucky first run, and a claim inflated by 3 to 10 SD. Every case has a first run that misses.

- An unlucky case is drawn again, up to 60 times, until its first run misses. Some are therefore
  1-in-60 flukes, which is hard on every method.
- A planted fault counts only if it moves the average score by more than the miss tolerance on ten
  seeds that no method sees. Weaker ones are dropped for every method, and their number is reported.
- If a version crashes on a dataset, its cases are dropped for every method and their number is
  reported. If the sound version crashes, all cases of that codebase and dataset go.
- A reader's answer that cannot be used counts as silence. No reader is asked twice.

## Methods

- `triage`: `src/axiom/triage.py` with the reader's answer. It uses 8 reruns, plus 8 of the repaired
  code when the reader reports a mistake, plus 4 for each value of an open setting it has to try. In
  practice that came to 14.6 runs a case on average, but one case can use more than 16.
- `16 runs, trained`: a classifier over the first miss, 8 reruns and four black-box checks twice
  each, trained on all practice cases (listed under "Commands"). The strongest run-only method in
  practice.
- Shown for comparison: `8 reruns, rule`, and `reader's word alone`, which believes the reader
  without testing repairs and skips the data audit.

## Primary outcome

A call is right when it names SETUP (mistake, damaged data or omitted setting), LUCK or CLAIM. The
score averages the three, with the three kinds of SETUP counting equally. Outcome: `triage` minus
`16 runs, trained`, with a 95% interval that resamples whole codebases.

| Result | Condition |
|---|---|
| SUPPORTED | the interval is entirely above zero, and `triage` recognises at least 80% of false claims |
| NOT SUPPORTED | anything else |

## Secondary outcomes

True claims accused, by each method and as a difference. Right calls for each kind of case. The exact
cause named (BUG, DATA or UNSTATED). Cases where the code and the claim are both wrong, and where a
setting is omitted and the claim is false: reported apart, never in the primary outcome.

## Known weaknesses, stated in advance

- The writers and the readers are LLMs, and some share a model. People may make mistakes that these
  readers miss.
- Papers here state everything except, at most, one setting. Real papers omit more.
- Codebases are 300 to 600 lines on small tables. Nothing here speaks to large models.
- Anthony has not recorded a prediction. They delegated the decisions on 2026-12-26.
- The tool was changed after seeing practice results, so the practice scores below flatter it.
- The writers' brief was changed before the final writers started: longer codebases, more files.

## Practice result, for reference (12 codebases, 191 cases)

`triage` 0.925, `16 runs, trained` 0.709, difference +0.216 (95% interval 0.155 to 0.275). True
claims accused: 3% against 27%.

## Prediction by the assistant that built this

Written before the freeze, with the sealed material unopened.

- `triage` scores 0.87 and `16 runs, trained` 0.70. The difference is +0.17, and I give 85% to
  SUPPORTED.
- True claims accused: 6% by `triage`, 25% by the trained rival.
- Readers propose a repair that restores the claim for 21 of the 24 mistakes, fewer than in practice
  because the codebases are longer. They flag a mistake in at most 1 of the 12 sound versions.
- Weakest kind for `triage`: damaged data, because the audit has never met these eight kinds.

## Commands

    (after the tag, copy the twelve codebases to bugs/rounds/F and the fault file to
     bugs/rounds/F_faults.py, then check them against the fingerprints)
    python -m axiom.exam pack bugs/rounds/F PACKS data/roundF/key.json --master 2027
    python -m axiom.exam cases bugs/rounds/F data/roundF/cases.jsonl --final --per-codebase 3 \
        --faults bugs/rounds/F_faults.py --master 2027
    python -m axiom.exam judge bugs/rounds/F data/roundF/cases.jsonl data/roundF/key.json \
        results/roundF/readers data/roundF/judged.jsonl --faults bugs/rounds/F_faults.py
    python -m axiom.grade data/roundF/judged.jsonl --out results/roundF/grade.json --train \
        data/day1.jsonl data/dev2.jsonl data/dev3.jsonl data/blind_dev.jsonl \
        data/blind_round2.jsonl data/data_faults.jsonl data/roundA/cases.jsonl \
        data/roundA/first_cases.jsonl

Each runs once. If a command fails for a reason outside the method, such as a full disk, it is run
again unchanged and the failure is noted under "Results".

---

# Results

Run once, on 2026-12-26. `src/` is unchanged since the tag. The fingerprints matched when the sealed
material was opened, and the readers' answers were committed before grading. No command was repeated.

## Primary outcome: SUPPORTED

285 cases, 12 codebases, 7 datasets.

| Method | Score | 95% interval | True claims accused |
|---|---|---|---|
| `triage` | **93.6%** | 91.3 to 95.6 | **9 of 141 (6.4%)** |
| `reader's word alone` | 84.5% | 82.5 to 86.4 | 32 of 141 (22.7%) |
| `16 runs, trained` | 77.6% | 67.9 to 86.3 | 20 of 141 (14.2%) |
| `8 reruns, rule` | 65.7% | 63.5 to 66.7 | 96 of 141 (68.1%) |

`triage` minus `16 runs, trained`: **+15.9 points, 95% interval 6.9 to 25.5**. `triage` recognised 36 of
36 false claims, where the rule asked for 80%. Accusations: -7.8 points, interval -15.6 to -0.7.

Dropped for every method: 37 faults too weak to matter, 2 unlucky cases that never missed, no crashes.

## Secondary outcomes

Share of cases where the right one of SETUP, LUCK and CLAIM was named:

| Kind of case | Cases | `triage` | `16 runs, trained` |
|---|---|---|---|
| Mistake in the code | 55 | 90.9% | 81.8% |
| Omitted setting | 21 | 85.7% | 76.2% |
| Damaged data | 31 | 74.2% | 77.4% |
| Unlucky first run | 34 | 97.1% | 79.4% |
| False claim | 36 | 100% | 75.0% |
| Mistake and false claim (not in the score) | 72 | 98.6% | 27.8% |
| Omitted setting and false claim (not in the score) | 36 | 77.8% | 47.2% |

Whenever `triage` blamed the setup in a scored case, it named the exact cause too: BUG in 50 of 55,
DATA in 23 of 31, UNSTATED in 18 of 21.

The readers found all 24 mistakes, reported nothing on the 12 sound versions, and named the omitted
setting in all 12 codebases. Their logs show that they stayed in their folders and ran no code.

## Where it fails

- **Damage done to both files alike.** 8 of the 9 accusations are two kinds of damage:
  `tables_pasted_out_of_step` (0 of 4 caught) and `labels_before_adjudication` (0 of 4). The audit
  compares the files with each other, so it cannot see this. The other six kinds were caught 23
  times out of 23, with no false alarm on the 7 sound datasets. The one large real miss in
  `docs/REAL_CASES.md` was of the invisible kind as well: one extra column, in both files.
- **An omitted setting can excuse a false claim.** In 8 of 36 such cases some reasonable value of the
  setting reached the inflated number, and the verdict was UNSTATED.
- **Small effects pass as luck.** In 5 cases the mistake was found and repaired, but the broken code
  was already close enough to the claim, or the change too small, to prove it was the cause.

## Predictions against results

| Predicted | Happened |
|---|---|
| `triage` 87% | 93.6% |
| `16 runs, trained` 70% | 77.6% |
| Difference +17 points | +15.9 |
| True claims accused 6% and 25% | 6.4% and 14.2% |
| 21 of 24 mistakes repaired | all 24 found; of the 23 with a scored case, all 23 proven at least once |
| At most 1 sound version flagged | 0 |
| Damaged data is the weakest kind | yes, 74.2% |

## Exploratory, decided after seeing the result

- Leaving out any one codebase moves the difference to between +13.7 and +18.3 points. By codebase it
  ranges from -5.6 to +40.7, and in two it is zero.
- `triage` minus `reader's word alone`: +9.1 points, interval 7.6 to 10.6. All of that comes from the
  data audit and the test of each repair. The reader alone already beats the trained rival.
- **Runs used by `triage`: 14.1 on average, 24 at most, more than 16 in 17% of cases.** Among the cases
  with at most 16 runs the difference is +8.2 points. That subset has few omitted settings, so it
  is a different mix, but part of the advantage does depend on extra runs in some cases.
- Reading cost about 11,000 tokens per codebase.
- Found later by running the grading on Linux: the trained rival scores 78.8% there instead of 77.6%,
  because its forest breaks ties by rounding. The lead is then +14.8 points, interval 6.1 to 24.2. The
  numbers of the other three methods do not change.
