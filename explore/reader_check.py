"""EXPLORATORY: did each reader point at the planted mistake?  reader_check.py ROUND KEY ANSWERS

It compares places, not meaning: a correct repair made in another file counts as a miss here, so
read the listed misses by hand. The exam does not use this. It runs each repair instead.
"""

import json
import sys
from pathlib import Path


def changed_lines(sound: Path, broken: Path) -> dict[str, set[int]]:
    """Line numbers of the broken version that differ from the sound one, per file."""
    import difflib

    out = {}
    for f in sorted(broken.glob("*.py")):
        a, b = (sound / f.name).read_text().splitlines(), f.read_text().splitlines()
        lines = set()
        for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, a, b, False).get_opcodes():
            if tag != "equal":
                lines |= set(range(j1 + 1, max(j2, j1 + 1) + 1))
        if lines:
            out[f.name] = lines
    return out


root, key, answers = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3])
tally = {}
for reader in sorted({k.split("/")[0] for k in key}):
    if not (answers / f"{reader}.json").exists():
        continue
    said = json.loads((answers / f"{reader}.json").read_text())
    for k, (cb, version) in sorted(key.items()):
        if not k.startswith(reader + "/"):
            continue
        found = said[k.split("/")[1]]
        found = found["mistakes"] if isinstance(found, dict) else found
        truth = changed_lines(root / cb / "sound", root / cb / version)
        near = []
        for x in found:
            text = (root / cb / version / Path(x["file"]).name).read_text()
            at = text[: text.index(x["old"])].count("\n") + 1 if x["old"] in text else -99
            span = range(at - 3, at + x["old"].count("\n") + 4)
            near.append(bool(truth.get(Path(x["file"]).name, set()) & set(span)))
        hit, extra = any(near), sum(not n for n in near)
        t = tally.setdefault(version, [0, 0, 0])
        t[0] += 1
        t[1] += hit
        t[2] += extra > 0
        if version == "gap":
            hit = False  # nothing in a gap version is a mistake
        note = "" if version == "sound" else json.loads(
            (root / cb / "NOTES.json").read_text())[version]["name"]
        if extra or (version.startswith("bug") and not hit):
            print(f"{k} {cb}/{version} [{note}] hit={hit} other findings={extra}")
            for x, n in zip(found, near):
                if not n:
                    print("     ", x["file"], x["confidence"], x["why"][:230])
print({v: f"read {n}, planted mistake found {h}, folders with another finding {e}"
       for v, (n, h, e) in sorted(tally.items())})
