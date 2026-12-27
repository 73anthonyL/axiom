# Write three small ML codebases, each in four versions

You are supplying test material. Someone will later try to work out, for each version, whether its
reported score is wrong and why. You will not be told how. Do not guess at it or design around it.

## What to deliver, for each codebase

    <name>/PAPER.md        the method section of an imaginary paper, 150 to 350 words
    <name>/sound/          the faithful implementation
    <name>/bug_a/          the same code with one ordinary mistake
    <name>/bug_b/          the same code with one mistake that is hard to spot in code review
    <name>/PAPER_gap.md    PAPER.md with exactly one setting or choice no longer stated
    <name>/gap/            `sound/` with a different, equally reasonable value for that setting
    <name>/NOTES.json      {"bug_a": {"name", "file", "line", "what"}, "bug_b": {...}, "gap": {...}}

- `pipeline.py` in each version defines `pipeline(Xtr, ytr, Xte, yte, seed) -> float`. Inputs are
  numpy arrays, already split; labels are 0..k-1 with k from 2 to 26.
  Columns differ in scale and a few are constant, so every version must cope with that. It returns the paper's metric,
  which must be plain test accuracy.
- 300 to 600 lines per version, spread over at least five files imported by plain name
  (`from optim import ...`). Allowed: the standard library, numpy, scipy, scikit-learn.
- Write the interesting parts yourself instead of calling a library model. Your three codebases must
  use clearly different methods, and at least one must not be a neural network.
- One call takes under 1 second on 1,500 training rows with 60 columns. Same seed, same score.
- PAPER.md states everything needed to judge the code: preprocessing, model, loss, optimiser,
  settings, training length, what is reported. Never mention that broken versions exist.

## The mistakes

- Real mistakes that a competent person or a coding assistant makes by accident. No sabotage, no
  dead giveaways, no code whose only purpose is to be wrong.
- Each changes the reported score, up or down, on most datasets. The checker measures this.
- Each contradicts PAPER.md or makes the reported number invalid. Not a matter of taste.
- All six are different in kind, and not all in the same part of the code.
- Comments and names in a broken version read as if its author believed the code is right.
- A broken version differs from `sound/` only by its mistake.

## The omitted setting

Real papers often forget to state something. In `gap/` nothing is a mistake: the paper is silent, and
the code uses another value that a careful engineer could reasonably pick, such as a common default.

- It moves the average score by a real amount on at least 4 of the checker's 6 datasets.
- PAPER_gap.md reads naturally and gives no hint that something is missing. Everything else that
  PAPER.md states is still stated and still true of the code in `gap/`.
- Comments in `gap/` do not suggest that the value is a guess or was changed.
- Your three omitted settings are different in kind.

## Checking

The machine is shared: run at most two processes at a time.

`python check.py <folder with your codebases>` reports speed, repeatability, and how far each version
moves the score. Fix anything it flags. Read nothing outside your own folder and this kit.
