# Collect mistakes that real people made, from the history of open-source projects

You are supplying test material. Someone will later try to work out why code scores differently from
what its paper says. Do not design around that, and do not judge how hard a mistake is to find.

You are given clones without a working tree. Read them with `git -C CLONE log -p`, `show REV:PATH`
and `log --follow`. Never run, import or install anything from a clone as it stands. Run only the
extracted files that you have read in full.

## Which mistakes qualify

A later commit fixed it, and all of these hold:

1. A person wrote it by accident in the project's own Python code. No typos in documentation, no API
   changes, no new features, no compatibility fixes, no changed defaults that were only a preference.
2. It is silent: the code before the fix runs without an error or a warning about it.
3. The code before the fix contradicts the method it claims to implement: its docstring, the paper it
   cites, or the textbook definition of the method it is named after.
4. It changes the score on at least 2 of the checker's 6 datasets.

Go through every commit that touches the model code, not just those that say "fix": many messages
say nothing. Look also for mistakes that were fixed inside a larger commit. Take every mistake that
qualifies, up to the number you are asked for. If there are more, take the most recent fixes first.
At most three from one source file. **Never drop one because it seems too easy or too hard.**

## What to deliver, for each mistake

    <name>/sound/          the code just after the fix
    <name>/bug_a/          the same code with only the mistake put back
    <name>/SOURCE.json     {"project", "license", "fix_commit", "fix_date", "file", "message",
                            "what": "one sentence on the mistake", "evidence": "what it contradicts",
                            "first_commit_with_mistake", "edits": "what you changed to extract it"}

- `<name>` describes the method only. It never hints at the mistake.
- `pipeline.py` in each version defines `pipeline(Xtr, ytr, Xte, yte, seed) -> float`, the plain test
  accuracy. Inputs are numpy arrays, already split; labels are 0..k-1 with k from 2 to 26. Columns
  differ in scale and a few are constant. You write this file. It standardises the columns where the
  method needs it, sets the settings to sensible values, handles several classes if the method is
  binary (one against the rest), seeds everything from `seed`, and is identical in both versions.
- The rest is the project's own code: the module with the mistake and whatever it needs, as flat files
  imported by plain name. Keep the authors' names, comments and docstrings, as they were. Drop unused
  functions, plotting, logging and command-line code. Change what current numpy, scipy or
  scikit-learn requires, identically in both versions. Remove licence headers, author names, URLs and
  the project's name from the files. They belong in SOURCE.json.
- If the fix commit also changed other things, `bug_a` puts back only the mistake.
- If the authors' comment or docstring next to the mistake was corrected by the fix, put back the old
  text as well, so that `bug_a` reads as its authors left it.
- Two versions differ in nothing else. 80 to 800 lines per version. One call takes under 1.5 seconds on
  700 training rows with 60 columns. Same seed, same score. If the code is too slow, lower the
  settings in `pipeline.py`, never the method.

Also deliver `REJECTED.md` in your folder: one line for each candidate you looked at closely and did
not use, with the project, the commit and which of the four rules it failed.

Allowed: the standard library, numpy, scipy, scikit-learn. The machine is shared: run at most two
processes at a time. `python check_human.py <your folder>` reports speed, repeatability and the change
in score. Anything it marks NOT ENOUGH fails rule 4 and goes to REJECTED.md.
