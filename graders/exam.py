"""The exam of docs/prereg/graders.md: bugs that the maintainers of lm-evaluation-harness fixed.

    python graders/exam.py build CASES.jsonl HARNESS.git WORK     even pull requests
    python graders/exam.py held-out CASES.jsonl HARNESS.git WORK  odd ones, once, with frozen code

Every named task runs on the code just before the fix and just after it, on the same rows.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.append(str(Path(__file__).parents[1] / "src"))
from axiom.survey import survey  # noqa: E402

LABELS = ("score", "prompt")
HALF = {"build": 0, "held-out": 1}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    middle, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (middle - half) / d, (middle + half) / d


def checkout(git: str, sha: str, folder: Path) -> str:
    """The harness as it was at one commit, without its history."""
    if not folder.exists():
        part = folder.with_suffix(".part")
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        tar = subprocess.run(["git", f"--git-dir={git}", "archive", sha, "lm_eval"], check=True,
                             capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", part], input=tar, check=True)
        part.rename(folder)
    return str(folder.resolve())


def complaints(report: dict) -> dict[tuple[str, str], dict]:
    return {(c["check"], c["column"]): c for c in report.get("complaints", [])}


def run(case: dict, git: str, work: Path) -> dict:
    """Test one case before and after its fix."""
    out = {k: case[k] for k in ("pr", "label", "tasks")}
    saved = work / "results" / f"{case['pr']}.json"
    if saved.exists():
        return json.loads(saved.read_text())
    if not case["tasks"]:
        return out | {"result": "not testable", "why": ["no task named"]}
    ran = {}
    for when in ("before", "after"):
        folder = checkout(git, case[{"before": "before_sha", "after": "merge_sha"}[when]],
                          work / "code" / f"{case['pr']}-{when}")
        try:
            ran[when] = {r["name"]: r for r in survey(case["tasks"], folder, work / "rows",
                                                      workers=1)}
        except RuntimeError as e:
            ran[when] = {t: {"name": t, "skipped": str(e)[-300:]} for t in case["tasks"]}
        shutil.rmtree(folder)
    out |= judge(case["tasks"], ran) | {"runs": ran}
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(out, indent=1))
    return out


def judge(tasks: list[str], ran: dict) -> dict:
    gone, stay, why, tested = [], [], [], 0
    for t in tasks:
        a, b = ran["before"].get(t, {}), ran["after"].get(t, {})
        skipped = [r.get("skipped", "missing") for r in (a, b) if r.get("skipped", "missing")]
        if skipped:
            why.append(f"{t}: {skipped[0]}")
            continue
        tested += 1
        old, new = complaints(a), complaints(b)
        gone += [c | {"task": t} for k, c in old.items() if k not in new]
        stay += [c | {"task": t} for k, c in new.items()]
    result = ("not testable" if not tested else "caught clearly" if any(c["sure"] for c in gone)
              else "caught" if gone else "missed")
    return {"result": result, "gone": gone, "still": stay, "why": why}


def main() -> None:
    half, cases, git, work = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
    todo = [c for c in map(json.loads, Path(cases).read_text().splitlines())
            if c["label"] in LABELS and c["pr"] % 2 == HALF[half]]
    only = {int(x) for x in sys.argv[5:]}
    todo = [c for c in todo if not only or c["pr"] in only]
    with ThreadPoolExecutor(3) as pool:
        done = list(pool.map(lambda c: run(c, git, work), todo))
    for r in done:
        print(r["pr"], r["label"], r["result"], r["tasks"][:2], *sorted(
            {f"{'!' if c['sure'] else '?'}{c['check']}" for c in r.get("gone", [])}),
            *(r.get("why", [])[:1]))
    count = {k: sum(r["result"] == k for r in done)
             for k in ("caught clearly", "caught", "missed", "not testable")}
    n = len(done) - count["not testable"]
    low, high = wilson(count["caught clearly"], n)
    print(count, f"caught clearly {count['caught clearly']}/{n}, 95% {low:.0%} to {high:.0%}")


if __name__ == "__main__":
    main()
