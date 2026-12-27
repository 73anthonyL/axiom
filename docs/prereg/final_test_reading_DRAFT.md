# Final test: read the code first, or run it?

DRAFT, not registered. Only relevant if Anthony chooses the short study. TODOs are Anthony's.

## Question

A reproduction missed. Does reading the code first name an unseen bug more often than spending the
same effort on extra training runs, without excusing claims that really are false?

## Cases

- **Bugs:** at least 20 types, 30 if possible, written by people who have not heard how any method
  works. TODO: who. One bug per pipeline.
- **Code:** pipelines the reader cannot know by heart, a few hundred lines each. The development
  tests used 35-line files and scikit-learn, and one reader said it relied partly on memory.
- **Sound pipelines:** at least 20, used for unlucky-seed and false-claim cases. With 20 and no false
  alarms, the true rate could still be as high as 14%.
- **Datasets:** the eight in `FINAL_DATASETS`, never diagnosed before.

## Methods

- `read`: an LLM reads the code against the paper's method. If it reports a mistake, the verdict is
  BUG. If not, 3 reruns decide between LUCK and CLAIM.
- `checks`: the four day 1 checks, twice each, with the Bayesian model.
- `reruns`: 8 reruns, same model.

The reader's model, prompt and number of attempts are frozen, along with `src/`, before any bug file
is opened.

## Primary outcome

Share of bug cases named BUG, `read` minus `checks`, with a 95% interval that resamples bug types.

| Result | Condition |
|---|---|
| SUPPORTED | interval entirely above zero, and `read` names at least 90% of false claims |
| NOT SUPPORTED | anything else |

Secondary: true claims accused; false alarms on sound pipelines; the same faults moved into the data
file, where reading the code should fail.

## Number of bug types

Simulated from the 24 blind types (`explore/final_power.py`): the chance that the interval excludes
zero, against `checks`. It assumes new bugs resemble the old ones, so treat it as optimistic.

| Reader finds | 12 types | 20 types | 30 types |
|---|---|---|---|
| 95% of bugs | 0.83 | 0.94 | 0.98 |
| 80% of bugs | 0.54 | 0.64 | 0.80 |

## Prediction

TODO: Anthony, before any final case exists.
