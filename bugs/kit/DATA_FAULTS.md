# Eight ways a data file can be wrong

You are supplying test material. A team redoes a machine-learning experiment with correct code, but
their copy of the data is not the data the paper used. Write eight realistic ways that happens. You
will not be told how anyone will look for them. Do not guess at it or design around it.

Deliver one file, `data_faults.py`, using only numpy:

    def name_of_fault(Xtr, ytr, Xte, yte, rng):
        """One sentence: what happened to the files, and how it comes about in real life."""
        ...
        return Xtr, ytr, Xte, yte

    BLIND_BUGS = {f.__name__: f for f in (...)}

- `Xtr`, `Xte` are float arrays (rows, columns). `ytr`, `yte` are integer labels 0..k-1, k from 2 to
  26. `rng` is a numpy RandomState: draw the severity and the affected rows or columns from it.
- Return new arrays and leave the inputs unchanged. Labels stay integers within 0..k-1. No NaN.
- The eight differ in kind: rows, columns, labels, values, units, joins, versions, exports. They may
  touch the training file, the test file, or both.
- Each moves the test accuracy of an ordinary classifier, up or down, by at least 1.5 points on most
  datasets of 500 to 700 training rows with 5 to 60 columns. Not by wrecking the data: a team would
  not notice at a glance.

`python check_faults.py data_faults.py` measures the effect. Read nothing outside your folder and
this kit.
