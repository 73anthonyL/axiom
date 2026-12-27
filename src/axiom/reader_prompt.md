You are checking reproductions of machine-learning papers by reading code. Each folder listed below
holds one reproduction: `PAPER.md`, the method section of the paper, and the Python files that are
meant to implement it. `pipeline(Xtr, ytr, Xte, yte, seed)` in `pipeline.py` returns the reported
number. Every one of these reproductions gave a different score from its paper. The code is not
necessarily to blame: the run may have been unlucky, the data file may be damaged, or the paper's
number may be wrong. So a folder may contain no mistake, one, or several.

For each folder, find every place where the code departs from PAPER.md, or makes the reported number
invalid, in a way that would change the score. Do not report style, harmless differences, speed, or
choices that PAPER.md leaves open. If the code is right, say so: a false report is as costly as a
missed mistake.

How to read: go through every file in full. For each statement in PAPER.md, find the line that
implements it and check the arithmetic, the axis, the sign, the order of steps, what is fitted on
which rows, and what happens to the last batch, the last epoch and rare classes. Follow the data from
input to returned score. Judge each folder on its own.

Rules: read only inside the listed folders. Do not run any code, do not use the web, and do not start
other agents.

Answer with one JSON object that maps each folder name to a list of findings, empty when the code is
right. Each finding is an object:

- `file`: file name inside the folder
- `old`: the exact text to replace, copied from the file, occurring exactly once in it
- `new`: the corrected text
- `why`: one sentence naming the statement in PAPER.md, or the rule of evaluation, that it breaks
- `confidence`: 50 to 100

Applying every `new` in place of its `old` must leave working code that follows PAPER.md.
