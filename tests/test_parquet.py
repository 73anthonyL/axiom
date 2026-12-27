"""Rows out of Parquet files on the hub. The files are real, the network is not."""

import datetime
import io
import json
import time
from email.message import Message
from urllib.error import HTTPError

import pytest

from axiom import parquet, rows

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

FEATURES = {"n": {"_type": "Value", "dtype": "int64"},
            "text": {"_type": "Value", "dtype": "string"}}


def packed(numbers, text="word", group=100, features=FEATURES) -> bytes:
    table = pa.table({"n": list(numbers), "text": [f"{text} {n}" for n in numbers]})
    if features:
        about = {"huggingface": json.dumps({"info": {"features": features}})}
        table = table.replace_schema_metadata(about)
    out = io.BytesIO()
    pq.write_table(table, out, row_group_size=group, compression="none")
    return out.getvalue()


@pytest.fixture
def hub(monkeypatch):
    """Puts files on a pretended hub and returns the list of what is downloaded."""
    def use(**splits):
        asked = []
        files = {f"/default/{s}/{n:04d}.parquet": body
                 for s, bodies in splits.items() for n, body in enumerate(bodies)}

        def ask(url, kind, start=None, end=0, tries=4):
            if kind == "api":
                asked.append((kind, 0))
                return json.dumps({"default": {s: ["?"] * len(b) for s, b in splits.items()}}
                                  ).encode(), None, url
            body = next(b for name, b in files.items() if url.endswith(name))
            part = body[start:] if start < 0 else body[start:end]
            asked.append((kind, len(part)))
            return part, len(body), url
        monkeypatch.setattr(parquet, "ask", ask)
        monkeypatch.setattr(parquet, "listing", parquet.Listing())
        monkeypatch.setattr(rows, "ask_hub", None)  # the slow server must not be needed
        return asked
    return use


def fetched(tmp_path, asked=("test",), wanted=("test",), **k):
    assert rows.fetch(tmp_path, "some/data", None, set(asked), set(wanted), **k) is None
    return json.loads(rows.where(tmp_path, "some/data", None).read_text())["splits"]


def test_the_ends_of_a_large_file_cost_little(hub, tmp_path):
    body = packed(range(20_000), "a long text " * 20)
    asked = hub(test=[body])
    got = fetched(tmp_path)["test"]
    assert [r["n"] for r in got["rows"]] == [*range(50), *range(19_950, 20_000)]
    assert got["total"] == 20_000 and got["features"] == FEATURES
    assert sum(size for _, size in asked) < len(body) / 10
    assert len(asked) <= 5


def test_one_list_serves_all_splits_and_a_small_file_is_one_request(hub, tmp_path):
    asked = hub(test=[packed(range(120))], train=[packed(range(500))])
    got = fetched(tmp_path, wanted=("test", "train"))
    assert [kind for kind, _ in asked] == ["api", "files", "files"]
    assert len(got["train"]["rows"]) == 50 and len(got["test"]["rows"]) == 100


def test_rows_go_on_from_file_to_file(hub, tmp_path):
    hub(test=[packed(range(30)), packed(range(30, 200), group=7), packed(range(200, 220))])
    got = fetched(tmp_path)["test"]
    assert [r["n"] for r in got["rows"]] == [*range(50), *range(170, 220)]
    more = fetched(tmp_path, more=True)["test"]
    found = [r["n"] for r in more["rows"]]
    assert len(found) > 150 and len(set(found)) == len(found)


@pytest.mark.parametrize("odd", ["dates", "large rows", "no features", "too many files"])
def test_the_slow_server_is_asked_for_everything_odd(hub, tmp_path, monkeypatch, odd):
    body = packed(range(9), features=None if odd == "no features" else FEATURES)
    if odd == "dates":
        out = io.BytesIO()
        pq.write_table(pa.table({"day": [datetime.date(2026, 1, 1)]}).replace_schema_metadata(
            {"huggingface": json.dumps({"info": {"features": FEATURES}})}), out)
        body = out.getvalue()
    if odd == "large rows":
        monkeypatch.setattr(parquet, "MOST", 10)
    hub(test=[body] * (parquet.FILES + 1 if odd == "too many files" else 1))
    slow = []

    def ask_hub(what, **query):
        slow.append(what)
        return {"num_rows_total": 1, "rows": [{"row": {"n": 1}}], "features": []}
    monkeypatch.setattr(rows, "ask_hub", ask_hub)
    assert fetched(tmp_path)["test"]["rows"] == [{"n": 1}]
    assert slow == ["rows"]


def test_the_stated_limits_are_kept(monkeypatch):
    naps = []
    monkeypatch.setattr(time, "sleep", naps.append)
    limits = parquet.Limits()
    limits.note("api", '"api";r=400;t=200')
    limits.wait("api")
    assert not naps
    limits.note("api", '"api";r=3;t=200')
    limits.wait("files")
    assert not naps
    limits.wait("api")
    assert 195 < naps[0] <= 201


def test_a_busy_hub_is_asked_again_and_a_missing_file_is_not(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(parquet, "limits", parquet.Limits())
    for code, times in ((503, 4), (404, 1)):
        calls = []

        def opened(request, *_, code=code, calls=calls):
            calls.append(request)
            raise HTTPError("url", code, "", Message(), None)
        monkeypatch.setattr(parquet, "opened", opened)
        with pytest.raises(HTTPError):
            parquet.ask("https://example.org", "files", -10)
        assert len(calls) == times
        assert calls[0].get_header("Range") == "bytes=-10"
