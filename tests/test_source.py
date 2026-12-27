"""Tests for the exercise in docs/exercises/SOURCE_CHECK.md."""

import importlib.util
import time

import numpy as np
import pytest

from axiom.source import compare_with_source

FAULTS = "bugs/rounds/F_faults.py"


@pytest.fixture
def table():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(600, 8)) * [1, 50, 0.01, 1, 1000, 1, 3, 1]
    return X, rng.integers(0, 4, 600)


def split(X, y, seed=0):
    order = np.random.default_rng(seed).permutation(len(y))
    a, b = order[:400], order[400:560]  # 40 source rows are not used
    return X[a], y[a], X[b], y[b]


def damaged(name, files):
    spec = importlib.util.spec_from_file_location("faults", FAULTS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BLIND_BUGS[name](*files, np.random.RandomState(1))


def check(files, X, y):
    Xtr, ytr, Xte, yte = files
    return compare_with_source(np.vstack([Xtr, Xte]), np.concatenate([ytr, yte]), X, y)


def test_a_sound_split_is_clean(table):
    found = check(split(*table), *table)
    assert not any(len(found[k]) for k in ("labels_differ", "rows_missing", "columns_out_of_step"))


def test_rounding_on_export_is_not_damage(table):
    Xtr, ytr, Xte, yte = split(*table)
    found = check((Xtr.astype(np.float32), ytr, Xte.astype(np.float32), yte), *table)
    assert not len(found["rows_missing"]) and not len(found["labels_differ"])


def test_repeated_rows_with_different_labels(table):
    """Two source rows with equal measurements and labels 0 and 1. Using each once is sound. Using
    one of them twice is not: the second copy of that label is not in the source."""
    X, y = table[0].copy(), table[1].copy()
    X[1], y[0], y[1] = X[0], 0, 1
    assert not len(compare_with_source(X[:5], y[:5], X, y)["labels_differ"])
    twice = compare_with_source(X[:5], np.r_[0, 0, y[2:5]], X, y)
    assert len(twice["labels_differ"]) == 1


def test_finds_exactly_the_changed_labels(table):
    Xtr, ytr, Xte, yte = split(*table)
    files = damaged("labels_before_adjudication", (Xtr, ytr, Xte, yte))
    changed = np.flatnonzero(np.r_[ytr != files[1], yte != files[3]])
    found = check(files, *table)
    assert len(changed) and sorted(found["labels_differ"]) == sorted(changed)
    assert not len(found["rows_missing"])


def test_names_the_columns_that_slipped(table):
    clean = split(*table)
    files = damaged("tables_pasted_out_of_step", clean)
    slipped = np.flatnonzero((clean[0] != files[0]).any(axis=0))
    found = check(files, *table)
    assert len(found["rows_missing"]) > 50
    assert list(found["columns_out_of_step"]) == list(slipped)


def test_one_changed_cell(table):
    Xtr, ytr, Xte, yte = split(*table)
    Xtr = Xtr.copy()
    Xtr[7, 4] += 5
    assert list(check((Xtr, ytr, Xte, yte), *table)["rows_missing"]) == [7]


def test_is_fast_enough():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20000, 60)), rng.integers(0, 5, 20000)
    files = damaged("tables_pasted_out_of_step", (X[:15000], y[:15000], X[15000:], y[15000:]))
    start = time.perf_counter()
    check(files, X, y)
    assert time.perf_counter() - start < 10
