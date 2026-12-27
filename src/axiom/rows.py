"""A few rows of a dataset on Hugging Face, as data only: no code of the dataset is run."""

from __future__ import annotations

import hashlib
import json
import re
import ssl
import tempfile
import threading
import time
import urllib.error
import urllib.parse
from pathlib import Path

from axiom import parquet
from axiom.web import opened

MISSING = "no rows downloaded"
HUB = "https://datasets-server.huggingface.co"
PAGE = 50             # rows from the start and from the end of each split
MORE = 12             # further places in a split, for tasks that use only a part of a dataset
PACE = 1.0            # seconds between two requests to the server for rows


class NoRows(ValueError):
    def __str__(self):
        return "none of the downloaded rows belongs to this task"


class Hub:
    """Asks the dataset server slowly, because it blocks an address that asks too fast."""

    def __init__(self):
        self.lock, self.next = threading.Lock(), 0.0

    def wait(self, more: float = 0) -> None:
        with self.lock:
            now = time.time()
            self.next = max(self.next, now + more) + PACE
            pause = self.next - PACE - now
        time.sleep(max(0, pause))

    def __call__(self, path: str, tries: int = 8, **query) -> dict:
        url = f"{HUB}/{path}?{urllib.parse.urlencode(query)}"
        for n in range(tries):
            self.wait()
            try:
                with opened(url, 60) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or n == tries - 1 or (
                        e.code != 429 and n == 2):
                    raise
                if e.code == 429:
                    self.wait(60)
            except (urllib.error.URLError, TimeoutError) as e:
                if n == tries - 1 or isinstance(getattr(e, "reason", 0), ssl.SSLError):
                    raise
        raise AssertionError


ask_hub = Hub()


def today(path: str) -> str:
    """The present name of a dataset. The hub follows a renaming, its server for rows does not."""
    try:
        with opened("https://huggingface.co/api/datasets/" + urllib.parse.quote(path), 30) as r:
            return json.load(r)["id"]
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError):
        return path


def where(cache: Path, path: str, name: str | None) -> Path:
    key = hashlib.sha256(json.dumps([path, name]).encode()).hexdigest()[:20]
    return cache / f"{key}.json"


def known(cache: Path, path: str, name: str | None, wanted: set[str]) -> set[str]:
    """Those of the wanted splits that need no download, because they are saved or do not exist."""
    file = where(cache, path, name)
    saved = json.loads(file.read_text()) if file.exists() else {}
    return wanted if "error" in saved else wanted & set(saved.get("splits", {}))


def quick(path: str, name: str | None, wanted: set[str], asked: set[str], have: dict) -> set[str]:
    """Fills `have` from the Parquet files, which has no limit of one request per second. Returns
    the splits that it could not read."""
    try:
        there = parquet.listing(path)
        config = name or ("default" if "default" in there else next(iter(there)))
        if not name and config != "default" and len(there) > 1 or config not in there:
            return wanted
    except (parquet.Unsuited, ImportError, StopIteration):
        return wanted
    left = set()
    for s in sorted(wanted or set(there[config])):
        try:
            split = parquet.split(path, config, s)
            total = split.total
            rows = split.rows(range(min(PAGE, total)))
            if total > PAGE and s in (asked or {s}):
                rows += split.rows(range(max(PAGE, total - PAGE), total))
            have[s] = {"total": total, "config": config, "rows": rows,
                       "features": split.features()}
        except Exception:  # whatever is odd about a file, the server for rows is asked next
            left.add(s)
    return left


def fetch(cache: Path, path: str, name: str | None, asked: set[str], wanted: set[str],
          more: bool = False) -> str | None:
    """Save rows of every wanted split, or the reason why the dataset has none. Returns the reason
    if the download itself failed, which is not saved. A split that some task takes its questions
    from (`asked`) gives its end too, because many files are sorted, and with `more` it gives rows
    from all over."""
    file = where(cache, path, name)
    got = json.loads(file.read_text()) if file.exists() else {"path": path, "name": name}
    have = got.setdefault("splits", {})
    thin = {s for s in asked & set(have) if more and have[s] and not have[s].get("more")}
    if "error" in got or wanted and wanted <= set(have) and not thin:
        return
    now, every = path, not wanted
    left = quick(path, name, wanted - set(have), asked, have) if every or wanted - set(have) else ()

    def get(config: str, split: str) -> None:
        def page(offset):
            return ask_hub("rows", dataset=now, config=config, split=split, offset=offset,
                           length=PAGE)
        first = page(0)
        total, rows = first["num_rows_total"], first["rows"]
        if total > PAGE and split in (asked or {split}):
            rows += page(max(PAGE, total - PAGE))["rows"]
        have[split] = {"total": total, "config": config, "rows": [r["row"] for r in rows],
                       "features": {f["name"]: f["type"] for f in first["features"]}}
    try:
        for s in sorted(thin):
            total, config = have[s]["total"], have[s].get("config") or name or "default"
            length = min(100, max(1, (total - 2 * PAGE) // MORE))
            places = [PAGE + (total - 2 * PAGE) * k // MORE for k in range(MORE)
                      if total > 2 * PAGE]
            try:
                split = parquet.split(path, config, s)
                found = [r for at in places for r in split.rows(range(at, at + length))]
            except Exception:
                found = [r["row"] for at in places for r in ask_hub(
                    "rows", dataset=today(path), config=config, split=s, offset=at,
                    length=length)["rows"]]
            have[s]["rows"] += found
            have[s]["more"] = True
        try:
            for s in sorted(wanted - set(have)):
                get(name or "default", s)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise
            now = today(path)
        if every and (left or not have) or wanted - set(have):  # a wrong name, so ask for the list
            listed = ask_hub("splits", dataset=now, **({"config": name} if name else {}))["splits"]
            configs = list(dict.fromkeys(s["config"] for s in listed))
            config = name or ("default" if "default" in configs else configs[0])
            there = {s["split"] for s in listed if s["config"] == config}
            for s in sorted((wanted & there or there) - set(have)):
                get(config, s)
            have.update({s: None for s in wanted - set(have)})  # so that nobody asks again
    except (urllib.error.HTTPError, KeyError, IndexError) as e:
        if getattr(e, "code", 404) in (429, 500, 502, 503, 504) or have:
            return str(e)  # a busy server is no fact about the dataset, so it is not saved
        got["error"] = f"no rows from Hugging Face: {e}"
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        return str(e)
    file.write_text(json.dumps(got))


def split_names(split: str) -> list[str]:
    """The names in a split like "train[:100]+test". The part in brackets is ignored."""
    return re.sub(r"\[[^]]*\]", "", split).split("+")


def local(cache: Path):
    """Stands in for datasets.load_dataset and returns the saved rows, from disk like the original,
    so that `map` remembers its results between two calls."""
    import datasets

    def load_dataset(path, name=None, *_, split=None, **options):
        if options.get("data_files"):
            raise ValueError("the task reads files that are not Hugging Face rows")
        file = where(cache, path, name or options.get("data_dir"))
        saved = json.loads(file.read_text()) if file.exists() else {"error": MISSING}
        if "error" in saved:
            raise ValueError(saved["error"])
        out = datasets.DatasetDict()
        for s, d in saved["splits"].items():
            if d is None:
                continue
            try:
                kinds = datasets.Features.from_dict(d["features"])
                out[s] = datasets.Dataset.from_list(d["rows"], features=kinds)
            except Exception:  # images and dates do not survive the trip as JSON
                out[s] = datasets.Dataset.from_list(d["rows"])
        folder = tempfile.mkdtemp(prefix="rows")
        out.save_to_disk(folder)
        out = datasets.load_from_disk(folder)
        if not split:
            return out
        parts = split_names(split)
        absent = [s for s in parts if s not in out]
        if absent:
            raise ValueError(MISSING if absent[0] not in saved["splits"]
                             else f"the dataset has no split {absent[0]}")
        return out[split] if parts == [split] else datasets.concatenate_datasets(
            [out[s] for s in parts])
    return load_dataset
