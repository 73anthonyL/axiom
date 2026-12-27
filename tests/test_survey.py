"""Downloads, the connectors, the time limit and the exam's bookkeeping.

The last test runs the real harness on saved rows. It needs `lm_eval`, so CI has a job for it."""

import importlib.util
import json
import os
import signal
import ssl
import sys
import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom import lmeval, parquet, rows, survey

sys.path.append(str(Path(__file__).parents[1] / "graders"))
import exam  # noqa: E402
import stops  # noqa: E402


class FakeHub:
    """Answers like the dataset server for one dataset with the splits train (3) and test (120)."""

    def __init__(self, fail=None):
        self.asked, self.fail = [], fail

    def __call__(self, path, **q):
        self.asked.append((path, q.get("split"), q.get("offset")))
        if self.fail:
            raise urllib.error.HTTPError("url", self.fail, "no", {}, None)
        if path == "splits":
            return {"splits": [{"config": "main", "split": s} for s in ("train", "test")]}
        if q["config"] != "main" or q["split"] not in ("train", "test"):
            raise urllib.error.HTTPError("url", 404, "no", {}, None)
        size = {"train": 3, "test": 120}[q["split"]]
        there = range(q["offset"], min(size, q["offset"] + q["length"]))
        return {"num_rows_total": size, "rows": [{"row": {"n": n}} for n in there],
                "features": [{"name": "n", "type": {"dtype": "int64", "_type": "Value"}}]}


def nothing(path):
    raise parquet.Unsuited("no Parquet files")


@pytest.fixture
def hub(monkeypatch):
    def use(**k):
        fake = FakeHub(**k)
        monkeypatch.setattr(rows, "ask_hub", fake)
        monkeypatch.setattr(rows, "today", lambda path: path)
        monkeypatch.setattr(parquet, "listing", nothing)
        return fake
    return use


def saved(cache, name="main"):
    return json.loads(rows.where(cache, "some/data", name).read_text())


def test_rows_from_the_start_and_the_end_are_saved_once(hub, tmp_path):
    fake = hub()
    rows.fetch(tmp_path, "some/data", "main", {"test"}, {"train", "test"})
    splits = saved(tmp_path)["splits"]
    assert [r["n"] for r in splits["test"]["rows"]] == [*range(50), *range(70, 120)]
    assert len(splits["train"]["rows"]) == 3
    before = len(fake.asked)
    rows.fetch(tmp_path, "some/data", "main", {"test"}, {"test"})
    assert len(fake.asked) == before


def test_a_wrong_name_falls_back_to_what_is_there(hub, tmp_path):
    hub()
    rows.fetch(tmp_path, "some/data", None, {"test"}, {"test", "validation"})
    assert saved(tmp_path, None)["splits"]["validation"] is None
    assert len(saved(tmp_path, None)["splits"]["test"]["rows"]) == 100


def test_a_task_without_rows_gets_rows_from_the_whole_file(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(rows, "PAGE", 10)
    fake = hub()
    rows.fetch(tmp_path, "some/data", "main", {"test"}, {"test", "train"})
    assert len(saved(tmp_path)["splits"]["test"]["rows"]) == 20
    rows.fetch(tmp_path, "some/data", "main", {"test"}, {"test", "train"}, more=True)
    found = [r["n"] for r in saved(tmp_path)["splits"]["test"]["rows"]]
    assert len(found) > 100 and len(set(found)) == len(found)
    before = len(fake.asked)
    rows.fetch(tmp_path, "some/data", "main", {"test"}, {"test", "train"}, more=True)
    assert len(fake.asked) == before


def test_a_split_that_another_task_did_not_need_is_noticed(hub, tmp_path):
    hub()
    rows.fetch(tmp_path, "some/data", "main", {"test"}, {"test", "dev"})
    ask = lambda *splits: rows.known(tmp_path, "some/data", "main", set(splits))  # noqa: E731
    assert ask("test", "train") == {"test"}
    assert ask("dev") == {"dev"}  # does not exist, so there is nothing to download
    assert rows.known(tmp_path, "other/data", None, {"test"}) == set()


def test_groups_and_tags_lead_to_a_task(tmp_path):
    pytest.importorskip("yaml")
    file = tmp_path / "group.yaml"
    file.write_text("group: g\ntask:\n  - group: inner\n    task: [a_tag, b]\n")
    old = {"g": {"type": "group", "task": -1, "yaml_path": str(file)},
           "a_tag": {"type": "tag", "task": ["one", "two"], "yaml_path": -1},
           "one": {"type": "task", "yaml_path": "x"}}
    assert lmeval.first_member(SimpleNamespace(task_index=old), "g") == "one"
    kind = SimpleNamespace
    new = {"g": kind(kind=kind(name="GROUP"), yaml_path=file, tags=set()),
           "a_tag": kind(kind=kind(name="TAG"), yaml_path=None, tags={"two", "one"}),
           "one": kind(kind=kind(name="TASK"), yaml_path="x", tags={"a_tag"})}
    assert lmeval.first_member(SimpleNamespace(task_index=new), "g") == "one"


def test_a_template_is_read_once_and_not_shared(monkeypatch):
    texts = {"a": {"include": "base"}, "b": {"include": "base"}, "base": {"metrics": ["acc"]},
             "x": {"include": "y"}, "y": {"include": "x"}}
    read = []

    def load_yaml(path, *, resolve_func=True, recursive=True, _seen=None):
        _seen = set() if _seen is None else _seen
        if path in _seen:
            raise ValueError("Include cycle")
        _seen.add(path)
        read.append(path)
        own = texts[path]
        return loader.load_yaml(own["include"], resolve_func=resolve_func, _seen=_seen) | {
            "of": path} if "include" in own else json.loads(json.dumps(own))
    loader, index = SimpleNamespace(load_yaml=load_yaml), SimpleNamespace(load_yaml=load_yaml)
    monkeypatch.setitem(sys.modules, "lm_eval", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "lm_eval.tasks",
                        SimpleNamespace(_index=index, _yaml_loader=loader))
    lmeval.read_templates_once()
    a, b = (index.load_yaml(n, resolve_func=False) for n in "ab")
    assert read == ["a", "base", "b"]
    a["metrics"].append("f1")
    assert b == {"metrics": ["acc"], "of": "b"}
    for n in "xyx":
        with pytest.raises(ValueError, match="cycle"):
            index.load_yaml(n, resolve_func=False)
    index.load_yaml("a")  # with functions, nothing is remembered
    assert read[-2:] == ["a", "base"]


def test_a_prompt_template_is_compiled_once(monkeypatch):
    compiled = []
    env = SimpleNamespace(from_string=lambda text: compiled.append(text) or text.upper())
    utils = SimpleNamespace(env=env)
    monkeypatch.setitem(sys.modules, "lm_eval", SimpleNamespace(utils=utils))
    monkeypatch.setitem(sys.modules, "lm_eval.utils", utils)
    lmeval.compile_prompts_once()
    assert [env.from_string(t) for t in ("a", "b", "a")] == ["A", "B", "A"]
    assert compiled == ["a", "b"]
    del utils.env  # another version of the harness
    lmeval.compile_prompts_once()


def test_a_busy_server_is_not_saved_as_a_missing_dataset(hub, tmp_path):
    hub(fail=429)
    assert "429" in rows.fetch(tmp_path, "some/data", "main", {"test"}, {"test"})
    assert not list(tmp_path.iterdir())
    hub(fail=404)
    rows.fetch(tmp_path, "some/data", "main", {"test"}, {"test"})
    assert "404" in saved(tmp_path)["error"]


def test_a_failed_download_says_why(monkeypatch, tmp_path):
    def boxed(job, readable, timeout):
        wants = {"wants": [["some/data", "main", ["test"]]]}
        return [{"name": n} | (wants if job["step"] == "plan" else
                               {"skipped": f"ValueError: {rows.MISSING}"}) for n in job["tasks"]]

    def no_certificate(url, timeout):
        raise urllib.error.URLError(ssl.SSLCertVerificationError("no certificate"))
    monkeypatch.setattr(survey, "boxed", boxed)
    monkeypatch.setattr(rows, "opened", no_certificate)
    monkeypatch.setattr(rows, "PACE", 0)
    found = survey.survey(["a"], None, tmp_path)
    assert "no certificate" in found[0]["skipped"]


def test_other_right_answers_are_found_in_the_data():
    row = {"answer": {"aliases": ["David Seville", "Ross Bagdasarian"], "type": "Wikipedia"}}
    assert lmeval.also_right(row, ["David Seville"]) == ["David Seville", "Ross Bagdasarian"]
    assert lmeval.also_right({"question": ["a", "b"]}, ["a"]) == []
    talk = {"questions": ["Who?", "When?"], "answers": {"input_text": ["Ann.", "In 1987."]}}
    assert lmeval.also_right(talk, ["In 1987."]) == []
    row = {"mc2": {"labels": [1, 1, 0]}}
    assert lmeval.also_right_choices(row, ["x", "y", "z"], [0]) == ["x", "y"]
    assert lmeval.also_right_choices(row, ["x", "y", "z"], [2]) == []


def test_the_time_limit_survives_a_grader_that_uses_the_alarm():
    import signal

    def slow():
        signal.alarm(0)
        end = time.process_time() + 5
        while time.process_time() < end:
            try:
                sum(range(1000))
            except Exception:
                pass
    with pytest.raises(survey.TooSlow):
        survey.with_time_limit(1, slow)


def test_a_grader_that_waits_for_another_program_is_stopped():
    with pytest.raises(survey.TooSlow):
        survey.with_time_limit(0.1, lambda: time.sleep(20))
    time.sleep(0.4)  # the clock of finished work is off


def test_a_signal_that_comes_late_is_ignored():
    assert survey.with_time_limit(5, lambda: "done") == "done"
    os.kill(os.getpid(), signal.SIGPROF)
    time.sleep(0.05)


def test_a_slow_grader_gets_fewer_questions(monkeypatch):
    now = {"process_time": 0.0, "monotonic": 0.0}
    monkeypatch.setattr(survey, "time", SimpleNamespace(
        process_time=lambda: now["process_time"], monotonic=lambda: now["monotonic"]))

    def affordable(computing=0.0, waiting=0.0, start=0.0):
        def pass_time(replies):
            now["process_time"] += start + computing * len(replies)
            now["monotonic"] += start + (computing + waiting) * len(replies)
            return {i: {"acc": 1.0} for i in replies}
        return survey.affordable(SimpleNamespace(
            questions=[SimpleNamespace(right=["1"])] * 100, choosing=False, grade_all=pass_time))
    fits = survey.SECONDS / 2 / survey.REPLIES / 100  # seconds a reply, with all 100 questions
    assert affordable(computing=0.9 * fits) == 100
    assert affordable(computing=1.5 * fits) == 50
    assert affordable(computing=9 * fits) == survey.ENOUGH
    assert affordable(waiting=2 * fits) == 100  # as on a busy computer
    assert affordable(waiting=30 * fits) == survey.ENOUGH
    assert affordable(start=0.3) == 100


def test_a_grader_that_lacks_a_package_keeps_its_questions():
    def grade(i, reply):
        raise ImportError("no jieba")
    b = SimpleNamespace(questions=[SimpleNamespace(right=["1"])] * 100, choosing=False,
                        grade=grade, grade_all=None)
    assert survey.affordable(b) == 100


def report(*found, **more):
    return {"name": "t", "complaints": [{"check": c, "column": "acc", "sure": c != "part"}
                                        for c in found], "skipped": "", **more}


@pytest.mark.parametrize("before,after,result", [
    (report("right"), report(), "caught clearly"),
    (report("part"), report(), "caught"),
    (report("right"), report("right"), "missed"),
    (report(), report("right"), "missed"),
    (report("right"), report(skipped="no rows"), "not testable"),
])
def test_the_exam_counts_only_complaints_that_the_fix_removes(before, after, result):
    assert exam.judge(["t"], {"before": {"t": before}, "after": {"t": after}})["result"] == result


@pytest.mark.parametrize("answer,ends,gone", [
    ("R. H. Thomson", ["\n", ".", ","], True), ("September 8, 2017", [","], True),
    ("Paris.", ["."], False), (" Paris\n", ["\n"], False), ("Paris", ["\n", "."], False),
    ("<a>2</a>", ["</a>"], False), ("* one\n* two", ["\n"], True)])
def test_a_stop_string_inside_an_answer(answer, ends, gone):
    assert stops.lost(answer, ends) is gone


def test_wilson():
    low, high = exam.wilson(8, 10)
    assert (round(low, 3), round(high, 3)) == (0.49, 0.943)


HARNESS = os.environ.get("HARNESS")  # a checkout, if lm_eval is not installed


@pytest.mark.skipif(not (HARNESS or importlib.util.find_spec("lm_eval")), reason="needs lm_eval")
def test_the_real_harness_on_saved_rows():
    """copa puts two spaces before every answer, gsm8k is sound."""
    saved = Path(__file__).parent / "rows"
    found = {r["name"]: r for r in survey.survey(["copa", "gsm8k"], HARNESS, saved)}
    assert "two spaces" in [c["check"] for c in found["copa"]["complaints"]]
    assert found["gsm8k"]["graded"] and not found["gsm8k"]["complaints"]


def test_a_stuck_task_does_not_take_the_others_with_it(monkeypatch, tmp_path):
    def boxed(job, readable, timeout):
        lines = []
        for name in job["tasks"]:
            if name == "stuck" and job["step"] == "check":
                break  # out of time: this task and all after it are lost
            lines.append({"name": name, "wants": []})
        return lines
    monkeypatch.setattr(survey, "boxed", boxed)
    found = {r["name"]: r.get("skipped") for r in survey.survey(["a", "stuck", "b", "c"], None,
                                                              tmp_path)}
    assert found == {"a": None, "stuck": "the sandbox stopped at this task", "b": None, "c": None}
