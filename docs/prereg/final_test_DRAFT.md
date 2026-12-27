# Final test: do known-answer probes stop true claims being blamed for someone's bug?

DRAFT. Not registered. Needs Anthony's decisions (marked TODO) and prediction before any final case
is generated. Drafted 2026-12-26, before blind round 2 was scored.

**Do not register this as written.** Since it was drafted, blind round 2 found no advantage for the
probes over reruns, and an LLM reading the code beat both (`docs/DAY1_RESULTS.md`, sections 3 to 6).
A replacement is drafted in `final_test_reading_DRAFT.md`.

## Question

A reproduction missed because of a bug nobody listed in advance. How often does each method wrongly
conclude that the paper's claim is false?

## What is new relative to development

- **Datasets:** eight never diagnosed before (`FINAL_DATASETS`).
- **Bugs:** new blind sets, by authors who have not seen the probes. TODO: who. At least one human.
- **Cases:** 2 per bug and dataset, plus 5 unlucky-seed and 5 false-claim cases per dataset.
- Everything under `src/` is frozen by a git tag before the bug files are opened.

## Methods, all at about 8 training runs

- `reruns`: 8 reruns, read by the Bayesian model trained on catalogue cases.
- `checks`: the four day 1 checks, twice each, same model.
- `probes`: seven known-answer probes (4.5 runs of training work) and 3 reruns, fixed rule.

## Primary outcome

Accusation rate on blind bugs: the share of cases with a true claim called CLAIM.
Difference, `reruns` minus `probes`, with a 95% interval that resamples bug types and datasets.

| Result | Condition |
|---|---|
| SUPPORTED | interval entirely above zero, and probes name at least 90% of false claims |
| NOT SUPPORTED | anything else |

Secondary: `checks` minus `probes`; share of bugs caught by at least one probe; unlucky seeds named.

## Sample size

A bug fools the probes almost always or almost never, so bug types are the sample. In round 1,
3 of 12 escaped. TODO after round 2: choose the number of bug types from both rounds, not from
the number of cases.

## Not claimed

That probes find every bug, that planted bugs match real ones in frequency, or that this carries
over to large models. `OVERLAP` also needs a trusted implementation; the other six do not.
