# Built-in reader: does the command work as well as the graded setup?

Written and frozen on 2026-12-27, before the built-in reader saw any of these folders except one (see
"Weaknesses"). The Results section was added afterwards.

## Question

In all earlier tests the readers were agents: they opened the files themselves, in as many steps as they
wanted. The `axiom` command sends one message with everything in it, gives the model no tools, and allows
one round of corrections if a quoted line does not exist. That version has never been graded. Does it lose
anything?

## Setup

- **Folders and cases:** the 46 folders (23 programs, each broken and fixed), short papers and 216 cases of
  `short_papers.md`. Nothing is rebuilt.
- **Reader:** `axiom.reader.read` as shipped, `claude-opus-5-6` at effort `high`, through the `claude`
  program (`bugs/human/built_in.py`). One folder per question, so no reader sees two folders.
- **Compared with:** the 12 agent readers of the stress test, the same model, about the same folders
  (`results/shortN`).
- **Judging:** `axiom.exam judge`, once, after the answers are committed. Then graded once.
- **Asked again** only if no answer arrived: connection, usage limit, timeout. A refusal, or an answer in the
  wrong format, counts as "no mistake found".

## What counts

**Primary: built-in reader with checks minus agent readers with checks, on the mean over four kinds** (broken
code, luck, false claim, broken code with false claim), 95% interval from resampling whole programs.

- **AS GOOD** if the whole interval is above -0.05
- **WORSE** if the whole interval is below 0 and AS GOOD does not hold
- **OPEN** otherwise

I chose 5 points because that was the largest difference between two of the three models with checks.

Secondary: mistakes found and fixed versions flagged (checked by hand against the real fixes), the main
score of the earlier exams and its lead over `16 runs, trained`, true claims accused, entries dropped, time and
list price per folder.

## Prediction

The agents found 20 of 23 mistakes, flagged 1 of 23 fixed versions and reached 0.930 with checks. I expect the
built-in reader to find 19, flag 2 and reach 0.92. I give 60% to AS GOOD, 33% to OPEN and 7% to WORSE. The price
should be at most half, because nothing is read twice.

## Weaknesses

- These programs are used for the fourth time. I have seen every one of their results, but the prompt is the
  one of the first exam and has not been changed since.
- One folder (`bayesian_linear_classifier`, broken, short paper) was used on 2026-12-26 to try out the command, with
  a smaller model. Nothing was changed because of its answer.
- One run. The difference between two runs of the same setup is not known.
- The API path sends the same text but was tested only against a simulated server. This grades the path through the
  `claude` program.
