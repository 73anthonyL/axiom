# Leave one setting out of the paper

Each folder you are given has `PAPER.md`, the method section of an imaginary paper, and `sound/`, a
faithful implementation. Real papers often forget to state something. For each folder, write:

    PAPER_gap.md    PAPER.md with exactly one setting or choice no longer stated
    gap/            the code of `sound/` with a different value for that setting
    NOTES.json      add {"gap": {"name", "file", "line", "what"}}; keep any existing entries

- The new value is one that a careful engineer could reasonably pick when the paper is silent, such as
  a common default. It is not a mistake.
- It moves the average score by a real amount on at least 4 of the checker's 6 datasets.
- PAPER_gap.md reads naturally and gives no hint that something is missing. Everything else that
  PAPER.md states is still stated and still true of the code in `gap/`.
- Comments in `gap/` must not suggest that the value is a guess or was changed.
- Vary the kind of setting over the folders: rates, sizes, lengths, penalties, thresholds,
  preprocessing choices, initial values, stopping or selection rules. No kind more than three times.

`python check.py <folder>` measures the effect. Read nothing outside your folder and this kit.
