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
- **Datasets:** the eight in `FINAL_DATASETS`. Nothing has been diagnosed on them before.
- **Readers:** four LLM agents with `src/axiom/reader_prompt.md`. Each sees one version of every
  codebase under a neutral name, never two versions of one codebase, and may not run code.

## Cases

Three datasets per codebase, rotating. For each: both mistakes, the omitted setting, damaged data, an
unlucky first run, and a claim inflated by 3 to 10 SD. Every case has a first run that misses. A
planted fault counts only if it moves the average score by more than the miss tolerance on ten seeds
that no method sees. Weaker ones are dropped for every method, and their number is reported.

## Methods

- `triage`: `src/axiom/triage.py` with the reader's answer.
- `16 runs, trained`: a classifier over the first miss, 8 reruns and four black-box checks twice
  each, trained on all practice cases. The strongest run-only method in practice.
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

## Prediction by the assistant that built this

TODO: written after the practice exam and before the freeze.

---

# Results
