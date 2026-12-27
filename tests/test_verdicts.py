import numpy as np

from axiom.verdicts import crossed_ci, summarise


def row(cause, dataset="a"):
    return {"cause": cause, "dataset": dataset}


def test_only_true_claims_can_be_wrongly_accused():
    test = [row("leak"), row("odd_bug"), row("seed_luck"), row("false_claim")]
    said = {"reruns": ["CLAIM", "BUG", "CLAIM", "CLAIM"], "checks": ["BUG"] * 4,
            "probes": ["BUG", "CLAIM", "LUCK", "CLAIM"]}
    s = summarise(test, said)
    assert s["methods"]["reruns"]["accused_given_bug"] == 0.5
    assert s["methods"]["probes"]["CLAIM_named_correctly"] == 1
    assert s["methods"]["checks"]["CLAIM_named_correctly"] == 0
    assert "false_claim" not in s["accused_by_cause"]
    assert s["bug_types"] == 2


def test_interval_depends_on_bug_types_not_case_count():
    """Two of eight bugs always fool the method. More cases per bug must not narrow the interval."""
    def width(per_cell):
        bugs, data = np.meshgrid(np.arange(8), np.repeat(np.arange(10), per_cell))
        lo, hi = crossed_ci((bugs.ravel() < 2) * 1.0, bugs.ravel(), data.ravel())
        return hi - lo
    assert width(1) > 0.4 and abs(width(1) - width(20)) < 0.05
