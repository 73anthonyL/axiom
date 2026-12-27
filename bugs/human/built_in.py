"""Ask the reader that ships with axiom (src/axiom/reader.py) about every folder of a round.

    built_in.py ROUND PAPERS KEY OUT [--model MODEL] [--workers 4]

ROUND holds the code, PAPERS the PAPER.md of each codebase. OUT gets one file per folder of KEY,
then readers/readerN.json for `axiom.exam judge`. A folder that has an answer is not asked again.
"""

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from axiom import reader

NOTHING = {"mistakes": [], "open_choices": []}
RETRY = ("claude failed", "no answer after", "limit", "overloaded", "connection", "api error")
REFUSED = "usage policy"


def ask(job) -> str:
    name, code, paper, model, out = job
    file = out / "folders" / f"{name.replace('/', '_')}.json"
    if file.exists():
        return f"{name}: already answered"
    calls = []

    def counted(system, prompt, model):
        def run(*args, **kw):
            done = subprocess.run(*args, **kw)
            calls.append(done.stdout)
            return done
        local = SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired)
        return reader.ask_claude_code(system, prompt, model, local)

    start = time.time()
    try:
        said = reader.read(code, paper.read_text(), model, counted)
    except reader.ReaderError as e:
        if REFUSED not in str(e).lower() and any(x in str(e).lower() for x in RETRY):
            return f"{name}: NOT ANSWERED, ask again: {e}"
        said = NOTHING | {"error": str(e)}
    used = [json.loads(c) for c in calls]
    said["asked"] = {"seconds": round(time.time() - start), "requests": len(used),
                     "list_price_usd": sum(u.get("total_cost_usd") or 0 for u in used),
                     "models": sorted({m for u in used for m in u.get("modelUsage") or {}})}
    file.write_text(json.dumps(said, indent=1) + "\n")
    return f"{name}: {len(said['mistakes'])} mistakes, {said['asked']}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    for x in ("round", "papers", "key", "out"):
        ap.add_argument(x, type=Path)
    ap.add_argument("--model", default=reader.MODEL)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    key = json.loads(a.key.read_text())
    (a.out / "folders").mkdir(parents=True, exist_ok=True)
    (a.out / "readers").mkdir(exist_ok=True)
    jobs = [(k, a.round / cb / version, a.papers / cb / "PAPER.md", a.model, a.out)
            for k, (cb, version) in key.items()]
    with ThreadPoolExecutor(a.workers) as ex:
        for line in ex.map(ask, jobs):
            print(line, flush=True)
    done = {k: a.out / "folders" / f"{k.replace('/', '_')}.json" for k in key}
    if missing := [k for k, f in done.items() if not f.exists()]:
        raise SystemExit(f"{len(missing)} of {len(key)} folders have no answer yet: {missing}")
    for r in sorted({k.split("/")[0] for k in key}):
        answers = {k.split("/")[1]: json.loads(f.read_text()) for k, f in done.items()
                   if k.startswith(r + "/")}
        (a.out / "readers" / f"{r}.json").write_text(json.dumps(answers, indent=1) + "\n")
