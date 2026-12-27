"""Rows of a dataset on Hugging Face, read out of its Parquet files with range requests.

The hub keeps a Parquet copy of most public datasets. One request lists the files of all parts of a
dataset, and the end of a file says where each block of rows lies, so a few rows from a file of
several gigabytes cost a few small requests. The hub states its limits in every answer
(`RateLimit`), and `Limits` keeps to them.
"""

from __future__ import annotations

import io
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from axiom.web import opened

HUB = "https://huggingface.co"
TAIL = 1 << 18        # bytes of the first request, which hold all of a small file
MOST = 24 << 20       # bytes of one block of rows. Larger ones hold pictures or sound
FILES = 12            # most files of one split
SPARE = 25            # requests left for others who share the address


class Unsuited(Exception):
    """This dataset has to come from the slower server for rows."""


class Limits:
    """Waits when the hub says that few requests are left."""

    def __init__(self):
        self.lock, self.until = threading.Lock(), {}

    def wait(self, kind: str) -> None:
        with self.lock:
            pause = self.until.get(kind, 0) - time.time()
        if pause > 0:
            time.sleep(pause)

    def note(self, kind: str, header: str | None) -> None:
        found = re.search(r"r=(\d+);\s*t=(\d+)", header or "")
        if found and int(found[1]) < SPARE:
            with self.lock:
                self.until[kind] = time.time() + int(found[2]) + 1


limits = Limits()


class Redirects(urllib.request.HTTPRedirectHandler):
    """The hub sends the reader on to its storage, and only the first answer names the limits."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        limits.note("files", headers.get("RateLimit"))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def ask(url: str, kind: str, start: int | None = None, end: int = 0, tries: int = 4):
    """The answer to one request: its bytes, the size of the whole file and the final address."""
    headers = {} if start is None else {
        "Range": f"bytes={start}" if start < 0 else f"bytes={start}-{end - 1}"}
    for n in range(tries):
        limits.wait(kind)
        try:
            with opened(urllib.request.Request(url, headers=headers), 60, Redirects) as r:
                limits.note(kind, r.headers.get("RateLimit"))
                size = (r.headers.get("Content-Range") or "").rpartition("/")[2]
                return r.read(), int(size) if size.isdigit() else None, r.geturl()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or n == tries - 1:
                raise
            limits.note(kind, e.headers.get("RateLimit"))
            time.sleep(2 ** n)
        except (urllib.error.URLError, TimeoutError):
            if n == tries - 1:
                raise
            time.sleep(2 ** n)
    raise AssertionError


class Remote(io.RawIOBase):
    """A file on the hub that downloads only what is read. Keeps the end, where the index lies."""

    def __init__(self, url: str):
        self.tail, size, self.url = ask(url, "files", -TAIL)
        self.size = size if size is not None else len(self.tail)
        self.at = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=io.SEEK_SET):
        self.at = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.at, io.SEEK_END: self.size}[whence]
        return self.at

    def read(self, size=-1):
        end = self.size if size is None or size < 0 else min(self.size, self.at + size)
        start, self.at = self.at, max(self.at, end)
        if start >= end:
            return b""
        kept = self.size - len(self.tail)
        if start >= kept:
            return self.tail[start - kept:end - kept]
        return ask(self.url, "blocks", start, end)[0]


class Split:
    """The rows of one split, which can lie in several files."""

    def __init__(self, urls: list[str]):
        import pyarrow.parquet
        self.files = [pyarrow.parquet.ParquetFile(Remote(u), pre_buffer=True) for u in urls]
        self.total = sum(f.metadata.num_rows for f in self.files)

    def features(self) -> dict:
        about = (self.files[0].schema_arrow.metadata or {}).get(b"huggingface")
        found = json.loads(about)["info"]["features"] if about else None
        if not found:
            raise Unsuited("the file does not name its features")
        return found

    def rows(self, want: range) -> list[dict]:
        out, first = [], 0
        for file in self.files:
            for g in range(file.metadata.num_row_groups):
                group = file.metadata.row_group(g)
                here = range(max(want.start, first), min(want.stop, first + group.num_rows))
                if here:
                    if sum(group.column(c).total_compressed_size
                           for c in range(group.num_columns)) > MOST:
                        raise Unsuited("its rows are large")
                    table = file.read_row_group(g, use_threads=False)
                    out += table.slice(here.start - first, len(here)).to_pylist()
                first += group.num_rows
        try:
            json.dumps(out, allow_nan=False)
        except (TypeError, ValueError) as e:
            raise Unsuited("its rows are more than text and numbers") from e
        return out


class Listing:
    """Which files each dataset has. Asked once for each dataset, for all of its parts."""

    def __init__(self):
        self.lock, self.known, self.locks = threading.Lock(), {}, {}

    def __call__(self, path: str) -> dict[str, dict[str, list[str]]]:
        with self.lock:
            mine = self.locks.setdefault(path, threading.Lock())
        with mine:
            if path not in self.known:
                try:
                    body = ask(f"{HUB}/api/datasets/{urllib.parse.quote(path)}/parquet", "api")[0]
                    self.known[path] = json.loads(body)
                except (urllib.error.URLError, TimeoutError, ValueError) as e:
                    self.known[path] = Unsuited(str(e))
            found = self.known[path]
        if isinstance(found, Unsuited):
            raise found
        return found


listing = Listing()


def split(path: str, config: str, name: str) -> Split:
    """The files of a split under their direct address, which has the wider limit."""
    urls = listing(path).get(config, {}).get(name)
    if not urls or len(urls) > FILES:
        raise Unsuited("no Parquet files")
    base = f"{HUB}/datasets/{urllib.parse.quote(path)}/resolve/refs%2Fconvert%2Fparquet"
    return Split([f"{base}/{urllib.parse.quote(config)}/{urllib.parse.quote(name)}/{n:04d}.parquet"
                  for n in range(len(urls))])
