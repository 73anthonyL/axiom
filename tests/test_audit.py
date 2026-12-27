import pytest

from axiom.audit import audit
from axiom.pipeline import load_task


@pytest.fixture(scope="module")
def task():
    return load_task("satimage")


def test_a_sound_split_passes(task):
    assert audit(*task, (len(task[1]), len(task[3])))["failed"] == []


@pytest.mark.parametrize("name", ["SIZE", "REPEATS", "COLUMNS", "LABELS", "CLASSES"])
def test_each_test_catches_its_damage(task, name):
    Xtr, ytr, Xte, yte = (a.copy() for a in task)
    stated = (len(ytr), len(yte))
    if name == "SIZE":
        Xtr, ytr = Xtr[:400], ytr[:400]
    elif name == "REPEATS":
        Xtr[:300], ytr[:300] = Xte[:300], yte[:300]
    elif name == "COLUMNS":
        Xte[:, 0] *= 1.2
    elif name == "LABELS":
        yte[:120] = (yte[:120] + 1) % 6
    else:
        keep = yte != yte[0]
        Xte, yte, stated = Xte[keep], yte[keep], (len(ytr), int(keep.sum()))
    assert name in audit(Xtr, ytr, Xte, yte, stated)["failed"]
