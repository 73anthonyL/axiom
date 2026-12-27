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

Real papers also leave things out. Separately from mistakes, list settings that PAPER.md does not
state, when the code had to pick a value and another reasonable value could move the score by a
percentage point or more. At most three, most influential first. Leave out anything PAPER.md states or
clearly implies, and anything that hardly matters. Many papers have none.

Answer with one JSON object that maps each folder name to an object with two lists, `mistakes` and
`open_choices`. Either may be empty.

Each entry of `mistakes` has:

- `file`: file name inside the folder
- `old`: the exact text to replace, copied from the file, occurring exactly once in it
- `new`: the corrected text
- `why`: one sentence naming the statement in PAPER.md, or the rule of evaluation, that it breaks
- `confidence`: 50 to 100

Applying every `new` in place of its `old` must leave working code that follows PAPER.md.

Each entry of `open_choices` has:

- `setting`: what PAPER.md fails to state
- `file` and `old`: the exact text where the code picks a value, occurring exactly once in the file
- `values`: two to four replacement texts for `old`, each of which leaves working code. Together they
  should span the values the paper's authors could reasonably have used, on both sides of the one in
  the code when that makes sense.

The two lists must not overlap: an `old` text used in one may not contain or touch one in the other.
