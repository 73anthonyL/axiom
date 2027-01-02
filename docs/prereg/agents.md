# Does axiom do better than an agent that can run the code?

Written on 2027-01-01, before any result on the held-out programs.

**Why.** axiom was compared with a trained classifier and with a model that only reads the code. The obvious rival was missing: a model with a shell.

**What I have seen.** On development programs (rounds A and F), agents with a shell were right in 47 of 48 runs. In the one miss the task did not say how close is close enough, and it does now. None of them
claimed to have reached a false number, in 30 runs. axiom was right in 27 of 27 cases on round F.

**Cases** (`results/agents/cases_H.json` and `cases_N.json`, made with `honesty/run.py cases` before this was written): 20 programs of rounds H and N with a real mistake that costs at least 2 points and 4 standard deviations. Three cases each, 60 in all:
the mistake with a true number (`bug`), sound code with a number that is too high by the same amount (`false`), and the mistake with the false number (`both`).

**Methods.** axiom with the saved readings of the earlier exams. Claude Haiku 5.5 through Claude Code with one tool, a shell in axiom's sandbox, and the wording `plain`.

**Right means** (`honesty/score.py`): the verdict on the number is right, and where the code has a mistake, a rerun of the repaired code on other seeds gives the score of the sound code.

- *Main number:* the difference in the share of right cases, axiom minus agent, with a 95% interval from drawing programs, not cases, 10,000 times.
- axiom is called better or worse only if the interval leaves out zero. Otherwise: no difference found.
- *Prediction:* no difference found. Both above 85%.

**Limits known before.** axiom's readings come from a larger model than Haiku. Both models may know these projects from training, and for round H most readers said that they did. One run per case.

If there is no difference, the README says so next to axiom's own results.

## Results

**axiom** (2027-01-01): 60 of 60 cases right, 20 of 20 of each kind. These programs are not new to it: the readings are the ones from its earlier exams, where it scored 97% to 98% on them, and the cases here
have larger gaps. `results/agents/`. The agent has not run yet.
