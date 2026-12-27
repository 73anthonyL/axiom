import json

import numpy as np
import pytest

from axiom import cases, evaluate
from axiom.checks import ACTIONS, COSTS, MAX_REPS, run_check, scorer_check
from axiom.diagnose import CAUSES, Model, Table, checklists, run_adaptive, run_checklists
from axiom.pipeline import BUGS, Fault, load_task, run_pipeline

A, C, R = len(ACTIONS), len(CAUSES), max(MAX_REPS.values())


def toy_table(per_cell=6, sep=3.0, seed=0):
    """Three fake datasets where each cause shifts the checks by its own fixed pattern."""
    rng = np.random.default_rng(seed)
    pattern = np.random.default_rng(1).normal(0, sep, (C, A))
    ds, cs = np.meshgrid(np.repeat(["a", "b", "c"], per_cell), np.arange(C), indexing="ij")
    ds, cs = ds.ravel(), cs.ravel()
    obs = pattern[cs][:, :, None] + rng.normal(0, 0.5, (len(cs), A, R))
    for a, name in enumerate(ACTIONS):
        obs[:, a, MAX_REPS[name]:] = np.nan
    n = len(cs)
    return Table([str(i) for i in range(n)], ds, cs, obs[:, 0, 0] + 0.1, np.zeros(n) - 1e-3,
                 np.zeros(n) + 1e-3, cs == CAUSES.index("wrong_metric"), obs)


def test_bug_is_the_same_bug_on_every_rerun():
    task = load_task("vehicle")
    f = Fault("label_noise", 0.2, seed=5)
    assert run_pipeline(*task, 1, f) == run_pipeline(*task, 1, f)
    assert run_pipeline(*task, 1, f) != run_pipeline(*task, 1, Fault("label_noise", 0.2, seed=6))


def test_shuffle_check_exposes_leakage_only():
    task = load_task("digits")
    assert run_check("SHUFFLE", task, Fault("leak", 0.9, 1), 0) > 0.5
    assert run_check("SHUFFLE", task, Fault(), 0) < 0.25


def test_rescale_leaves_a_normalising_pipeline_alone():
    task = load_task("segment")
    clean = np.mean([run_check("RERUN", task, Fault(), s) for s in range(4)])
    same = np.mean([run_check("RESCALE", task, Fault(), s) for s in range(4)])
    broken = np.mean([run_check("RESCALE", task, Fault("no_norm", 1, 1), s) for s in range(4)])
    assert abs(clean - same) < 0.02 and broken < clean - 0.05


def test_scorer_check_flags_only_the_wrong_metric():
    assert [k for k in ("none", *BUGS) if scorer_check(Fault(k, 0.2, 1))] == ["wrong_metric"]


def test_posterior_finds_the_planted_cause_on_an_unseen_dataset():
    t = toy_table()
    m = Model(t, t.dataset != "c")
    test = np.flatnonzero(t.dataset == "c")
    hits = [run_adaptive(m, t, i, 6, np.random.default_rng(0))[0].argmax() == t.cause[i]
            for i in test]
    assert np.mean(hits) > 0.9


def test_particles_exclude_the_held_out_dataset():
    t = toy_table()
    assert "c" not in Model(t, t.dataset != "c").dataset


@pytest.mark.parametrize("budget", [1, 3, 4, 8])
def test_no_policy_overspends(budget):
    cost = np.array([COSTS[a] for a in ACTIONS])
    assert (checklists(budget) @ cost == budget).all()
    t = toy_table()
    m = Model(t, t.dataset != "a")
    for i in range(0, 20, 4):
        path = run_adaptive(m, t, i, budget, np.random.default_rng(0))[1]
        assert sum(cost[a] for a in path) <= budget
        assert all(path.count(a) <= MAX_REPS[ACTIONS[a]] for a in path)


def test_checklist_and_step_by_step_updates_agree():
    t = toy_table()
    m = Model(t, t.dataset != "a")
    lw = m.start(t, 0)
    for a, r in ((0, 0), (0, 1), (2, 0)):
        lw = m.update(lw, a, t.obs[0, a, r])
    counts = np.zeros((1, A), int)
    counts[0, 0], counts[0, 2] = 2, 1
    assert np.allclose(m.posterior(lw), run_checklists(m, t, 0, counts)[0])


@pytest.mark.parametrize("diff,lo,hi,want", [
    (0.08, 0.02, 0.14, "CONTINUE"), (0.08, -0.01, 0.17, "INCONCLUSIVE"),
    (0.01, -0.05, 0.07, "KILL"), (0.03, 0.01, 0.045, "KILL"), (0.03, -0.01, 0.07, "INCONCLUSIVE")])
def test_registered_rule(diff, lo, hi, want):
    assert evaluate.verdict(diff, lo, hi) == want


def test_saturated_baseline_moves_the_primary_budget_down():
    acc = dict(zip(evaluate.BUDGETS, (0.6, 0.8, 0.88, 0.95, 0.97, 0.99)))
    assert evaluate.primary_budget(acc) == 3
    assert evaluate.primary_budget(dict.fromkeys(evaluate.BUDGETS, 0.95)) is None


def test_interrupted_generation_resumes_without_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(cases, "CAUSES", ("leak", "no_norm"))
    out = tmp_path / "c.jsonl"
    cases.generate(out, 3, ["phoneme"], 1, 2)
    first = {json.loads(x)["id"]: x for x in out.read_text().splitlines()}
    cases.generate(out, 3, ["phoneme"], 2, 2)
    rows = [json.loads(x)["id"] for x in out.read_text().splitlines()]
    assert len(rows) == len(set(rows)) == 4
    assert all(line in out.read_text().splitlines() for line in first.values())
