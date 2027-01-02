"""The sorting of leaderboard answers, without any download."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "leaderboard"))
regrade = pytest.importorskip("regrade")
chart = pytest.importorskip("chart")
estimate = pytest.importorskip("estimate")
ranking = pytest.importorskip("ranking")
site = pytest.importorskip("site_data")


@pytest.mark.parametrize("kept, whole, tokens, how", [
    ("First find the total", "First find the total:", 6, ":"),
    ("so we get", " so we get:\n\n5 + 5", 9, ":"),
    ("#### 5\n\n", "#### 5\n\nQuestion", 9, "Question"),
    ("He has 5.", "He has 5.", 7, "self"),
    ("5, 5, 5", "5, 5, 5", 256, "limit"),
    ("He has 5.", "She has 5.", 7, "unknown"),
])
def test_ending(kept, whole, tokens, how):
    assert regrade.ending(kept, whole, tokens) == how


@pytest.mark.parametrize("kept, how, kind", [
    ("5 + 5 = 10\n#### 10\n\n", "Question", "right"),
    ("#### 1,000", "Question", "wrong"),
    ("#### $10", "Question", "refused"),
    ("#### 10.", "Question", "refused"),
    ("#### 10.00", "Question", "refused"),
    ("####10", "Question", "refused"),
    ("#### 12", ":", "wrong"),
    ("First find the total", ":", "cut"),
    ("The total is 10, so the answer", ":", "seen"),
    ("The total is 10.\n\n### User", ":", "none"),
    ("", ":", "none"),
    ("The total is 10.", "self", "none"),
    ("5, 5, 5", "limit", "long"),
])
def test_sort(kept, how, kind):
    assert regrade.sort(kept, how, "10") == kind


def test_only_the_official_pattern_gives_a_point():
    assert regrade.official("#### 1,234", "1234")
    assert not regrade.official("#### 1234.", "1234")
    assert not regrade.official("The answer is 1234", "1234")


def test_a_model_goes_on_right_after_its_first_colon():
    finish = pytest.importorskip("finish")
    words = ["First", " find", " the", " total", ":", " 5", ":", " 6"]

    def decode(tokens):
        return "".join(words[t] for t in tokens)
    assert finish.start(list(range(8)), decode) == [0, 1, 2, 3, 4]
    assert finish.start([0, 1, 4], decode) == [0, 1, 4]


def test_a_finished_answer_ends_where_the_next_question_begins():
    finish = pytest.importorskip("finish")
    assert finish.until("so 5.\n#### 5\n\nQuestion: How many?\n#### 7") == "so 5.\n#### 5\n\n"


def test_the_summary_counts_models_and_answers():
    count = pytest.importorskip("count")
    each = {"answers": 100, "agree": 100}
    found = [each | {"model": str(i), "score": i, "kinds": {"right": i, "cut": i, "seen": 1}}
             for i in range(1, 41)] + [{"model": "x", "skipped": "no GSM8K run"}]
    out = count.summary(found)
    assert (out["models"], out["with a GSM8K run"], out["sorted"]) == (41, 40, 40)
    assert out["cut share"]["median"] == 21.5
    assert out["models above"]["10%"] == [31, 77.5]
    assert out["kinds"]["seen"] == 40


def test_the_fit_recovers_the_chances_of_answers_it_did_not_see():
    draw = np.random.default_rng(1)
    ability, ease = draw.normal(0, 1.5, 300), draw.normal(0, 1, 200)
    true = 1 / (1 + np.exp(-(ability[:, None] + ease)))
    right, seen = draw.random(true.shape) < true, draw.random(true.shape) < 0.8
    chance = estimate.fit(right, seen)
    assert abs(chance - true)[~seen].mean() < 0.05
    changed = estimate.fit(right ^ ~seen, seen)      # answers it may not use make no difference
    assert np.allclose(chance, changed)


def test_the_fit_stays_finite_for_a_model_that_is_always_right_or_always_cut():
    right = np.array([[1, 1, 1], [0, 0, 0], [1, 0, 1], [1, 1, 0]], dtype=bool)
    seen = np.ones_like(right)
    seen[3] = False
    chance = estimate.fit(right, seen)
    assert np.isfinite(chance).all() and chance[0].min() > chance[2].min() > chance[1].max()


def test_auc_counts_ties_as_half():
    right = np.array([True, False, True, False])
    assert estimate.auc(np.array([.9, .1, .8, .2]), right) == 1
    assert estimate.auc(np.array([.5, .5, .5, .5]), right) == 0.5
    assert estimate.auc(np.array([.9, .9, .1, .2]), right) == 0.375


def test_the_chart_shows_the_published_numbers():
    lost = chart.shares()
    assert len(lost) == 6447 and sum(x > 10 for x in lost) == 1772
    for style in chart.STYLE:
        assert (chart.OUT / f"cut-{style}.svg").read_text() == chart.draw(lost, style)


def test_the_ranking_uses_the_row_with_the_counted_score_and_no_flagged_model():
    bad = sorted(ranking.FLAGGED)[0]                 # the table's own column is True for every row
    row = {"Flagged": True, "Average ⬆️": 50.0}
    table = [row | {"fullname": "a/x", "GSM8K": 10.0}, row | {"fullname": "a/x", "GSM8K": 20.004,
                                                              "Average ⬆️": 60.0},
             row | {"fullname": bad, "GSM8K": 30.0},
             row | {"fullname": "c/z", "GSM8K": 41.0}, row | {"fullname": "d/new", "GSM8K": 1.0}]
    assert ranking.match(table, {"a__x": 20.0, bad.replace("/", "__"): 30.0,
                                 "c__z": 40.0}) == {"a__x": 60.0}
    assert len(ranking.FLAGGED) == 113


def test_changes_of_rank():
    old = np.array([70.0, 60.0, 50.0, 50.0])
    assert list(ranking.places(old)) == [1, 2, 3, 4]
    assert ranking.moves(old, np.zeros(4)) == (0, 0, 0)
    many = np.arange(300, 0, -1) / 10                # the last of 300 gains enough to lead
    gain = np.where(np.arange(300) == 299, 600, 0)
    assert ranking.moves(many, gain) == pytest.approx((1, 100 / 300, 1))


def test_the_page_shows_the_published_table():
    table = site.rows()
    assert len(table) == 6540 and sum(row[1] for row in table) == 6447
    assert site.PAGE.read_text() == site.script(table)


def test_the_published_answers_give_the_published_test():
    test = site.json.loads((site.OUT / "estimate.json").read_text())["test 1, finished answers"]
    files = [site.json.loads(f.read_text()) for f in (site.OUT / "finished").glob("*.json")]
    right = {d["model"]: sum(a["right"] for a in d["answers"][:d["finished"]]) for d in files}
    assert right == {name: m["right"] for name, m in test["models"].items()}
    assert (sum(right.values()), test["answers"]) == (55, 240) and site.held({
        "test 1, finished answers": test})
    # Microsoft replaced the weights of Phi-3 after the leaderboard had tested it.
    assert all("april" in d["source"] for d in files if "Phi-3" in d["model"])


def test_estimates_reach_the_page_only_if_the_registered_test_held(tmp_path, monkeypatch):
    five = {str(i): {} for i in range(5)}
    assert site.held({"test 1, finished answers": {"models": five, "difference": -9.9}})
    assert not site.held({"test 1, finished answers": {"models": five, "difference": -10.0}})
    assert not site.held({"test 1, finished answers": {"models": {"a": {}}, "difference": 0.0}})
    (tmp_path / "models.csv").write_text(
        "model,part,skipped,right,refused,cut,seen\na__x,main,,900,3,60,6\nb__y,main,tokenizer,,,,\n")
    (tmp_path / "estimates.csv").write_text("model,estimate %\na__x,71.26\n")
    monkeypatch.setattr(site, "OUT", tmp_path)
    for gap, extra in ((-3.0, [71.3, 0, 0]), (12.0, [])):
        test = {"test 1, finished answers": {"models": five, "difference": gap}}
        (tmp_path / "estimate.json").write_text(site.json.dumps(test))
        assert site.rows() == [["a/x", 1, 900, 66, 3, *extra]]
