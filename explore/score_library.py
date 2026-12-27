"""EXPLORATORY: which of the six planted library bugs did a reader find?

Written before any reader's answer was seen. A bug counts as found when a finding names the right
file and a line within 3 of the planted one. Every other finding is listed, to be judged by hand.

    score_library.py PATCHED_DIR ANSWERS.json...
"""

import json
import sys
from pathlib import Path

from library_bugs import BUGS

NEAR = 3


def planted(root: Path) -> dict[str, tuple[str, int]]:
    where = {}
    for name, (file, _, new) in BUGS.items():
        new = new or "if i > self.n_layers_ - 2:"
        text = (root / "sklearn" / file).read_text()
        assert text.count(new) == 1, (name, text.count(new))
        # Patches may start with the newline or indentation of the line they change.
        where[name] = (file, text[: text.index(new)].count("\n") + 1)
    return where


if __name__ == "__main__":
    where = planted(Path(sys.argv[1]))
    print("planted:", where)
    for path in sys.argv[2:]:
        found, other = set(), []
        for x in json.loads(Path(path).read_text()):
            line = int(str(x["line"]).split("-")[0].split(",")[0])
            hit = [n for n, (f, at) in where.items()
                   if str(x["file"]).endswith(f) and abs(line - at) <= NEAR]
            found |= set(hit)
            if not hit:
                other.append(x)
        print(f"{Path(path).name}: found {len(found)}/{len(where)}; "
              f"missed {sorted(set(where) - found)}; other findings {len(other)}")
        for x in other:
            print("   OTHER", x["file"], x["line"], x["confidence"], x["what_is_wrong"])
