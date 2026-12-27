# Third exam: mistakes whose fix the readers cannot have seen

STATUS: DRAFT until the tag `fresh-exam-frozen` exists. After that tag nothing above the line
"Results" changes. `src/` is the same as at `final-exam-graded`.

## Question

In the second exam the readers knew every project they were asked about, and often remembered the right
code. Does the tool do as well when they cannot?

## What is different from the second exam

- **Every fix is dated 2026-11-01 or later, and the right code appears nowhere in the project's history
  before that** (`bugs/human/FRESH.md`, rule 5). The readers' stated knowledge ends in October 2026. If
  a reader remembers a project, it remembers the version with the mistake.
- The collectors chose the settings in `pipeline.py` before seeing a score, and could change them once.
- Readers get at most one program per project, as before. TODO readers with TODO programs each.
- Nobody is asked what they remember. The dates take the place of that question.

Everything else is as in `human_mistakes.md`: LLM agents collected the mistakes, other agents who saw
only the fixed version wrote the papers, new readers use the same prompt, the cases are built on the same
seven datasets by the same rules, and each step runs once. The trained rival learns from the cases of both
earlier exams.

## Material

TODO

## Outcome

Primary: balanced score over SETUP, LUCK and CLAIM, `triage` minus `16 runs, trained`, with a 95%
interval that resamples whole programs.

| Result | Condition |
|---|---|
| SUPPORTED | the interval is entirely above zero, and `triage` recognises at least 80% of false claims |
| NOT SUPPORTED | anything else |

Secondary: mistakes found by reading, checked by hand; findings in the fixed versions, checked by hand;
true claims accused; and the primary outcome with whole projects resampled.

## Known weaknesses, stated in advance

- "Cannot have seen" rests on the dates and on the model's stated knowledge limit. An older fork, a
  bug report or a discussion could describe the same mistake before November.
- Each paper was written from the fixed code and states nearly everything, so it contradicts the
  mistake more plainly than a real paper would.
- Many of the methods were not made for tables. The collectors put a classifier around them.
- I have read the titles of these commits. The readers have not.

## Prediction by the assistant that built this

TODO before the freeze.

---

# Results
