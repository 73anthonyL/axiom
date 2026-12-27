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
