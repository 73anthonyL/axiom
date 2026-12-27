from functools import partial

import numpy as np
import pytest

from axiom.pipeline import Fault, run_pipeline
from axiom.probes import PROBES, passed, run_probe, verdict


@pytest.mark.parametrize("name", PROBES)
def test_sound_pipeline_passes(name):
    assert all(passed(name, run_probe(name, run_pipeline, s)) for s in range(30))


@pytest.mark.parametrize("name,kind,severity", [
    ("MEMORISE", "label_noise", 0.05), ("FEW", "undertrain", 0.3), ("UNITS", "no_norm", 1),
    ("UNITS", "misalign", 0.05), ("SCORER", "wrong_metric", 1), ("LEAK", "leak", 0.2)])
def test_each_catalogue_bug_fails_its_probe(name, kind, severity):
    values = [run_probe(name, partial(run_pipeline, fault=Fault(kind, severity, s)), s)
              for s in range(8)]
    assert not any(passed(name, v) for v in values)


def test_verdict_blames_the_claim_only_when_every_probe_passes():
    good = {"MEMORISE": 1.0, "FEW": 1.0, "UNITS": 1.0, "SCORER": 0.75, "LEAK": 0.1,
            "SHAPE": 1.0, "OVERLAP": 0.82}
    assert verdict(good, [0.80, 0.81], claim=0.90, tolerance=0.01) == "CLAIM"
    assert verdict(good, [0.895, 0.905], claim=0.90, tolerance=0.01) == "LUCK"
    assert verdict(good | {"MEMORISE": 0.9}, [0.80], claim=0.90, tolerance=0.01) == "BUG"


def test_scorer_probe_answer_is_exact():
    X, y, Z, z = PROBES["SCORER"][0](np.random.default_rng(0))
    assert np.mean(Z.argmax(1) == z) == 0.75
