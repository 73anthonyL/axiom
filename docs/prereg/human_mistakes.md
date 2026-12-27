# Second exam: mistakes that people made

STATUS: DRAFT until the tag `human-exam-frozen` exists. After that tag nothing above the line
"Results" changes, and `src/` is the same as at `final-exam-graded`.

## Question

The first exam used mistakes that LLMs wrote on request, and LLMs found all of them. Does the same
tool, unchanged, do as well on mistakes that people made by accident and later fixed?

## Material

- **Mistakes:** taken from the git history of nine open-source projects by three LLM agents who
  followed `bugs/human/BUILDER.md`. A mistake qualifies if a person made it by accident, it is
  silent, it contradicts the method the code claims to implement, and it changes the score on at
  least 2 of 6 practice datasets. The agents were told not to judge how hard a mistake is to find.
  What they looked at and rejected is in `bugs/human/REJECTED.md`.
- **Two versions of each program:** just after the fix, and the same with only the mistake put back.
  `pipeline.py`, which feeds the data in, was written by the agents and is the same in both.
- **Papers:** written by other LLM agents who saw only the fixed version and followed
  `bugs/human/DESCRIBER.md`. They name the method and give the settings. They do not know that a
  broken version exists.
- **Readers:** four new LLM agents with the same `src/axiom/reader_prompt.md` as before. Each reads half
  of the programs, some broken and some fixed, never both versions of one.
- **Datasets:** the seven of the first exam. The tool was not changed after that exam, so nothing was
  fitted to them.

## Cases, methods and outcome

As in `final_exam.md`, with four kinds of case: the mistake, an unlucky first run, a false claim, and a
mistake with a false claim (reported apart). No omitted settings and no damaged data, because those
would have to be invented. Weak faults and crashes are dropped by the same rules.

The trained rival also learns from the cases of the first exam.

Primary outcome: balanced score over SETUP, LUCK and CLAIM, `triage` minus `16 runs, trained`, with a
95% interval that resamples whole programs.

| Result | Condition |
|---|---|
| SUPPORTED | the interval is entirely above zero, and `triage` recognises at least 80% of false claims |
| NOT SUPPORTED | anything else |

## Secondary outcomes

- Mistakes found by reading, out of all, checked by hand against the project's own fix.
- Mistakes proven: the repair restored the claim in at least one case.
- Findings in the fixed versions, each checked by hand. Some of these programs have other mistakes that
  the project fixed later or never, so a finding here can be right. All are listed.
- True claims accused.
- Results without the mistakes whose fix the readers say they remember.

## Known weaknesses, stated in advance

- **The readers may have seen these projects in training, fixes included.** After answering, each
  reader is asked which projects it recognised and which fixes it remembered. That is a self-report.
- The builders chose the settings in `pipeline.py`. For a few mistakes they tried several until the
  score moved enough. `SOURCE.json` says where.
- Most mistakes come from teaching projects written by one person. Several come from the same project.
- I have read the fixes, because I chose the projects. The readers have not.

## Prediction by the assistant that built this

TODO before the freeze.

---

# Results
