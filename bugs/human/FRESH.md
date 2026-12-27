# Collect mistakes whose fix nobody could have learned yet

Follow `BUILDER.md` in full, with these changes. The later test must not depend on what a reader
remembers about a project, so the fix has to be newer than anything a reader has seen.

- **Rule 5.** The fix is dated 2026-11-01 or later, and the right code appears nowhere in the project's
  history before that date. Check with `git log -S'<the corrected text>' -- <file>`. If the mistake
  was itself added after 2026-11-01, or an older version of the project had it right, reject it.
- At most four from one project, and at most two from one source file.
- **Choose the settings in `pipeline.py` before you see any score.** If the checker then says NOT
  ENOUGH, you may change them once, for a reason that you write under `edits` together with both
  results. After that it fails rule 4.
- The model may be meant for time series, uplift, encodings or outliers. That is fine if a natural
  classifier can be built on it. Examples: treat the columns of a row as a series, use the distance or
  the transform in front of a nearest-neighbour or linear classifier, turn columns into categories
  before an encoder, or use the outlier score per class. `pipeline.py` does that part.
- numba, Cython, torch and pandas are not installed. Python code under a numba decorator is fine:
  drop the decorator in both versions, and take fewer rows in `pipeline.py` if it is slow. Skip code
  that exists only in Cython or C++. Replace small uses of pandas by numpy, identically in both.
- `SOURCE.json` gets one more field, `"new_after_2026_11"`: how you checked rule 5.
- Text about the bug that was added with the fix (a changelog line, a comment such as "previously
  this was ...") is left out of both versions.
