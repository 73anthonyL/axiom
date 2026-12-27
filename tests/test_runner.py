"""What "crash-safe" means, as tests. Skipped until axiom.runner is written."""

import multiprocessing as mp
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from axiom.runner import RunStore


@pytest.fixture
def make(tmp_path):
    def _make(budget=100.0, tasks=1, cost=1.0):
        s = RunStore(tmp_path / "q.db", budget)
        for i in range(tasks):
            s.submit(f"t{i}", {"i": i}, cost)
        return s
    try:
        RunStore(tmp_path / "probe.db", 1).claim("w", 0, 1)
    except NotImplementedError:
        pytest.skip("runner not written yet")
    return _make


def test_a_leased_task_is_not_given_out_again(make):
    s = make()
    assert s.claim("a", now=0, lease_seconds=10).payload == {"i": 0}
    assert s.claim("b", now=5, lease_seconds=10) is None


def test_a_dead_workers_task_is_recovered(make):
    s = make()
    first = s.claim("a", now=0, lease_seconds=10)
    second = s.claim("b", now=11, lease_seconds=10)
    assert second.task_id == first.task_id and second.token > first.token


def test_a_stalled_worker_cannot_overwrite_its_replacement(make):
    s = make()
    slow = s.claim("a", now=0, lease_seconds=10)
    fast = s.claim("b", now=11, lease_seconds=10)
    assert s.complete(slow, {"score": 0.1}, now=12) is False
    assert s.complete(fast, {"score": 0.9}, now=13) is True
    assert s.complete(slow, {"score": 0.1}, now=14) is False
    assert s.results() == {"t0": {"score": 0.9}}


def test_a_late_result_counts_if_nobody_took_over(make):
    s = make()
    lease = s.claim("a", now=0, lease_seconds=10)
    assert s.complete(lease, {"score": 0.5}, now=99) is True


def test_a_result_is_accepted_once(make):
    s = make()
    lease = s.claim("a", now=0, lease_seconds=10)
    assert s.complete(lease, {"score": 0.5}, now=1) is True
    assert s.complete(lease, {"score": 0.7}, now=2) is False
    assert s.results() == {"t0": {"score": 0.5}}
    assert s.claim("b", now=100, lease_seconds=10) is None


def test_heartbeat_keeps_a_lease_and_reports_a_lost_one(make):
    s = make()
    lease = s.claim("a", now=0, lease_seconds=10)
    assert s.heartbeat(lease, now=8, lease_seconds=10) is True
    assert s.claim("b", now=15, lease_seconds=10) is None
    assert s.claim("b", now=19, lease_seconds=10) is not None
    assert s.heartbeat(lease, now=20, lease_seconds=10) is False


def test_crashed_attempts_count_against_the_budget(make):
    s = make(budget=3, tasks=1, cost=1)
    assert all(s.claim("a", now=t, lease_seconds=1) for t in (0, 10, 20))
    assert s.claim("a", now=30, lease_seconds=1) is None
    assert s.spent() == 3


def test_an_unaffordable_task_does_not_block_a_cheaper_one(make):
    s = make(budget=5, tasks=0)
    s.submit("a_big", {}, 10)
    s.submit("b_small", {}, 2)
    assert s.claim("w", now=0, lease_seconds=10).task_id == "b_small"


def test_state_survives_reopening_the_file(make, tmp_path):
    s = make(tasks=2)
    s.complete(s.claim("a", now=0, lease_seconds=10), {"ok": 1}, now=1)
    s.db.close()
    again = RunStore(tmp_path / "q.db", 100)
    assert len(again.results()) == 1 and again.spent() == 1


def test_workers_claiming_at_the_same_instant_get_different_tasks(make, tmp_path):
    make(tasks=300, budget=10_000)
    barrier = threading.Barrier(8)

    def grab(k):
        s = RunStore(tmp_path / "q.db", 10_000)
        barrier.wait()
        got = []
        while (lease := s.claim(f"w{k}", now=0, lease_seconds=1000)) is not None:
            got.append(lease.task_id)
        return got

    with ThreadPoolExecutor(8) as pool:
        taken = [t for got in pool.map(grab, range(8)) for t in got]
    assert len(taken) == len(set(taken)) == 300


def _work(path, name, suicidal):
    s = RunStore(path, 10_000)
    while (lease := s.claim(name, time.time(), 0.3)) is not None or len(s.results()) < 60:
        if lease is None:
            time.sleep(0.02)
            continue
        if suicidal and lease.payload["i"] % 7 == 3 and lease.token == 1:
            os.kill(os.getpid(), signal.SIGKILL)  # no cleanup, no goodbye
        s.complete(lease, {"i": lease.payload["i"], "by": name}, time.time())


def test_sixty_tasks_survive_workers_being_killed(make, tmp_path):
    make(budget=10_000, tasks=60)
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_work, args=(tmp_path / "q.db", f"w{k}", k < 4)) for k in range(6)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(30)
    assert sum(p.exitcode == -signal.SIGKILL for p in ps) >= 1
    s = RunStore(tmp_path / "q.db", 10_000)
    assert {r["i"] for r in s.results().values()} == set(range(60))
