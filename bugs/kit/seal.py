"""Fingerprint sealed test material without showing any of it.   seal.py FOLDER > seal.txt

One line per codebase or fault file: a SHA-256 over its file names and contents. Publish the lines
before the freeze; run it again after opening to show that nothing changed.
"""

import hashlib
import sys
from pathlib import Path


def files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file()
                  and not any(part.startswith(".") or part == "__pycache__"
                              for part in p.relative_to(folder).parts))


def seal(folder: Path) -> str:
    h = hashlib.sha256()
    for p in files(folder):
        h.update(f"{p.relative_to(folder)}\0{p.stat().st_size}\0".encode() + p.read_bytes())
    return h.hexdigest()


if __name__ == "__main__":
    for group in sorted(p for p in Path(sys.argv[1]).iterdir() if p.is_dir()):
        parts = [group] if group.name == "faults" else sorted(
            p for p in group.iterdir() if p.is_dir() and not p.name.startswith("."))
        for p in parts:
            print(seal(p), len(files(p)), p.relative_to(sys.argv[1]))
