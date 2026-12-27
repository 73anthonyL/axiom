# Exercise: catch damage that both data files share

**The gap.** axiom missed eight cases of data damage in the first exam. All eight were damage done to the
training file and the test file alike. `audit.py` compares those two files with each other, so when both
are wrong in the same way, they agree and nothing looks odd.

**Like you're ten.** Two friends copied the same wrong homework. Comparing their notebooks shows nothing.
You have to look at the textbook. Here the textbook is the published dataset.

**Your part:** write `compare_with_source` in `src/axiom/source.py`. The docstring says what to return, and
`tests/test_source.py` says when it is right. A private solution of about 40 lines passes all seven tests,
so they can be passed.

    uv run pytest tests/test_source.py

## Hints, one at a time

1. Start with the clean case: for each prepared row, find the source rows with the same measurements.
2. The files went through a text or float32 export, so `==` on floats fails. What does "same" mean for a
   column in the thousands and one in the hundredths?
3. Comparing every row with every source row is 20,000 x 20,000 x 60 numbers. Can you turn a row into one
   number that is almost never equal for different rows, sort, and only compare the near ties?
4. Two source rows can have the same measurements and different labels. Count how often each label is
   still available, and use it up.
5. When two tables were pasted together out of step, each row is made of two source rows. Which columns
   still agree with one of them?

## Then connect it

- Add `--source FILE.npz` to `axiom.triage`. If any label differs or any row is missing, the verdict is
  `DATA`, and the message says which rows or columns.
- `src/` was frozen for the exams. Using this in a new exam needs a new tag and new sealed damage, written
  by someone who has not seen this check.

## What you should be able to answer afterwards

- When does this check raise a false alarm? (Think of a paper that rescales or drops columns.)
- Why can it not say which of the two is right when a label differs?
- Why is the two-file audit still needed when there is a source table?
