"""Compare a regrade with the published grade.   same_grade.py NEW.json PUBLISHED.json

The verdicts under test must be identical. The trained rival is a forest, which breaks ties between
equally good splits by rounding, so its score moves by about a point between Linux and macOS. The
conclusion must not.
"""

import json
import sys

new, old = (json.load(open(p)) for p in sys.argv[1:3])
for method in ("triage", "reader's word alone", "8 reruns, rule"):
    assert new["methods"][method] == old["methods"][method], method
rival = "16 runs, trained"
moved = new["methods"][rival]["right"] - old["methods"][rival]["right"]
gap = new["triage_minus_trained_runs"]
print(f"rival moved by {100 * moved:+.1f} points; lead {100 * gap['right']:.1f}, "
      f"95% interval {[round(100 * x, 1) for x in gap['right_ci95']]}")
assert abs(moved) < 0.03 and gap["right_ci95"][0] > 0
