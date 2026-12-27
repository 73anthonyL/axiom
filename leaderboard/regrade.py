"""Grade again the GSM8K answers that models gave on Hugging Face's retired Open LLM Leaderboard.

The leaderboard published every answer of about 7,000 models. Its GSM8K task stopped a model at the
first ":", so "Let's find the total:" ended the answer. The stored text no longer shows the ":", but
the stored tokens do. This script turns the tokens back into text and sorts every answer by how it
ended. The rules were fixed in advance: docs/prereg/leaderboard.md.

    regrade.py names                    list the models                 -> WORK/names.json
    regrade.py run  dev|rest|all [k/n]  fetch and sort their answers    -> WORK/models/*.json

Needs `tokenizers<1`, the GSM8K test set as WORK/gsm8k_test.parquet and one tokenizer.json for each
family of models as WORK/tokenizers/NAME.json.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from axiom import parquet

WORK = Path(os.environ.get("REGRADE_WORK", "leaderboard_work"))
OWNER = "open-llm-leaderboard-old"
HUB = "https://huggingface.co"
LETTER = {"right": "R", "refused": "F", "wrong": "w", "cut": "C", "seen": "S", "long": "l",
          "none": "n", "unknown": "u"}
STOPS = (":", "Question")            # the task's own list is ":", "Question:", "Question"
LONGEST = 256                        # tokens a model could write
STATED = re.compile(r"#### (\-?[0-9\.\,]+)")          # the leaderboard's own pattern
# also reads "####5", "#### $5" and "#### 5."
LOOSE = re.compile(r"####[^\S\n]*[^\d\s.\-]{0,3}\s?(-?[\d,]*\.?\d+)")
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
TURN = re.compile(r"(?:^|\n)\W*(?:user|human|instruction|input|problem|exercise|example|q|system)"
                  r"\W*\d*\W*$", re.I)
parquet.TAIL = 1 << 16               # the index of these files is small


def official(text: str, gold: str) -> bool:
    """The leaderboard's grader: lm-evaluation-harness b281b092, lm_eval/tasks/gsm8k.py."""
    found = STATED.search(text)
    return bool(found) and found[1].strip().replace(",", "") == gold


def same(number: str, gold: str) -> bool:
    try:
        return float(number.replace(",", "")) == float(gold)
    except ValueError:
        return False


def ending(kept: str, whole: str, tokens: int) -> str:
    """What ended this answer: ':', 'Question', the length limit, the model itself, or 'unknown'."""
    kept, whole = kept.strip(), whole.lstrip()
    if not whole.startswith(kept):
        return "unknown"
    rest = whole[len(kept):].lstrip()
    for stop in STOPS:
        if rest.startswith(stop):
            return stop
    return "limit" if tokens >= LONGEST else "self"


def sort(kept: str, how: str, gold: str) -> str:
    """One word for what happened to this answer."""
    if official(kept, gold):
        return "right"
    loose = LOOSE.search(kept)
    if loose and same(loose[1], gold):
        return "refused"             # the right number, but written as $5, 5. or 5.00
    if "####" in kept:
        return "wrong"
    if how == ":" and (not kept.strip() or TURN.search(kept)):
        return "none"                # it was already writing the next question
    numbers = NUMBER.findall(kept) if how == ":" else []
    if numbers and same(numbers[-1], gold):
        return "seen"                # cut, but the last number before the cut is the right one
    return {":": "cut", "limit": "long", "unknown": "unknown"}.get(how, "none")


def names() -> list[str]:
    found, url = [], f"{HUB}/api/datasets?author={OWNER}&limit=1000"
    while url:
        with parquet.opened(urllib.request.Request(url), 90, parquet.Redirects) as r:
            found += [x["id"] for x in json.load(r) if "/details_" in x["id"]]
            more = re.search(r'<([^>]+)>; rel="next"', r.headers.get("Link") or "")
            url = more and more[1]
    found.sort()
    random.Random(0).shuffle(found)  # the first 100 were used to build this script
    return found


def latest(name: str) -> str | None:
    """The time stamp of the model's last GSM8K run."""
    try:
        text = parquet.ask(f"{HUB}/datasets/{name}/resolve/main/README.md", "files")[0]
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        text = parquet.ask(f"{HUB}/api/datasets/{name}/tree/main?recursive=1", "api")[0]
    text = text.decode("utf8", "replace")
    return max(re.findall(r"details_harness\|gsm8k\|5_([0-9T.\-]+)\.parquet", text), default=None)


def fetch(name: str, when: str):
    path = urllib.parse.quote(f"details_harness|gsm8k|5_{when}.parquet")
    file = pq.ParquetFile(parquet.Remote(f"{HUB}/datasets/{name}/resolve/main/{when}/{path}"))
    want = {"example", "predictions", "cont_tokens", "metrics", "acc"}
    return file.read(columns=[c for c in file.schema_arrow.names if c in want],
                     use_threads=False).to_pylist()


class Texts:
    """Turns tokens back into text with whichever tokenizer reproduces the stored answers."""

    def __init__(self, folder: Path):
        from tokenizers import Tokenizer
        self.all = {f.stem: Tokenizer.from_file(str(f)) for f in folder.glob("*.json")}

    def read(self, tokens: list[list[int]], kept: list[str]):
        """(name of the tokenizer, whole texts), or (None, None) if none fits 95% of the answers."""
        some = list(range(0, len(kept), max(1, len(kept) // 40)))

        def fit(name):       # families share words: the best fit, and then the larger vocabulary
            whole = self.decode(name, [tokens[i] for i in some])
            good = sum(fits(w, kept[i]) for w, i in zip(whole, some))
            return good, self.all[name].get_vocab_size()

        best = max(self.all, key=fit)
        if fit(best)[0] < 0.95 * len(some):
            return None, None
        return best, self.decode(best, tokens)

    def decode(self, name: str, tokens: list[list[int]]) -> list[str]:
        size = self.all[name].get_vocab_size()
        # numbers past the vocabulary are tokens that a fine-tune added, such as <|im_end|>
        known = [[t for t in x if 0 <= t < size] for x in tokens]
        return self.all[name].decode_batch(known, skip_special_tokens=True)


def fits(whole: str, kept: str) -> bool:
    return whole.lstrip().startswith(kept.strip()[:200])


def model(name: str, gold: dict, texts: Texts) -> dict:
    when = latest(name)
    if when is None:
        return {"model": name.split("details_")[1], "skipped": "no GSM8K run"}
    rows = fetch(name, when)
    out = {"model": name.split("details_")[1], "run": when, "answers": len(rows)}
    kept = [r["predictions"][0] if r["predictions"] else "" for r in rows]
    if len(rows) != len(gold) or any(r["example"] not in gold for r in rows):
        return out | {"skipped": "other questions"}
    said = [bool(r["acc"] if "acc" in r else r["metrics"]["acc"]) for r in rows]
    key = [gold[r["example"]] for r in rows]
    out["order"] = hashlib.sha1("\n".join(r["example"] for r in rows).encode()).hexdigest()[:8]
    out["agree"] = sum(official(k, g) == s for k, g, s in zip(kept, key, said))
    tokens = [[t for t in (x[0] if x and isinstance(x[0], list) else x or []) if t >= 0]
              for x in (r["cont_tokens"] for r in rows)]
    out["tokenizer"], whole = texts.read(tokens, kept)
    if whole is None:
        return out | {"skipped": "tokenizer", "score": sum(said)}
    kinds, ends, last = [], collections.Counter(), collections.Counter()
    for k, w, t, g in zip(kept, whole, tokens, key):
        how = ending(k, w, len(t))
        kinds.append(sort(k, how, g))
        ends[how] += 1
        if kinds[-1] in ("cut", "seen"):
            last[" ".join(k.split()[-2:])[-30:]] += 1
    return out | {"score": sum(said), "kinds": dict(collections.Counter(kinds)), "ends": dict(ends),
                  "before the cut": last.most_common(5),
                  "each": "".join(LETTER[k] for k in kinds)}


def run(part: str, share: str = "0/1", workers: int = 10) -> None:
    every = json.loads((WORK / "names.json").read_text())
    todo = {"dev": every[:100], "rest": every[100:], "all": every}[part]
    k, n = map(int, share.split("/"))
    todo = todo[k::n]
    gold = {r["question"]: r["answer"].split("#### ")[1].replace(",", "").strip()
            for r in pq.read_table(WORK / "gsm8k_test.parquet").to_pylist()}
    texts, folder = Texts(WORK / "tokenizers"), WORK / "models"
    folder.mkdir(exist_ok=True)

    def one(name):
        file = folder / (name.split("details_")[1] + ".json")
        if file.exists():
            return "had"
        try:
            found = model(name, gold, texts)
        except Exception as e:       # a later run tries this model again
            with open(WORK / "errors.txt", "a") as f:
                f.write(f"{name}\t{type(e).__name__}\t{str(e)[:200]}\n")
            return "error"
        file.with_suffix(".tmp").write_text(json.dumps(found))
        file.with_suffix(".tmp").rename(file)
        return found.get("skipped", "sorted")

    begin, count = time.time(), collections.Counter()
    with ThreadPoolExecutor(workers) as pool:
        for i, state in enumerate(pool.map(one, todo), 1):
            count[state] += 1
            if i % 100 == 0 or i == len(todo):
                print(i, dict(count), f"{time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    if sys.argv[1] == "names":
        (WORK / "names.json").write_text(json.dumps(names()))
    else:
        run(*sys.argv[2:4])
