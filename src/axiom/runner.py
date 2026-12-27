"""A run queue that survives crashes: work is never lost, never counted twice, never over budget.

Anthony writes claim, heartbeat and complete. tests/test_runner.py says when they are right.

The problem to solve: a worker can die at any moment, or merely stall and come back later. From
outside, dead and slow look the same. So a worker holds a *lease* that expires, and every new
lease on a task carries a higher *token*. A result is accepted only from the current token.

Time is always passed in as `now`, so tests can move the clock instead of sleeping.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    payload TEXT NOT NULL,
    cost REAL NOT NULL,
    token INTEGER NOT NULL DEFAULT 0,   -- how many times this task has been leased
    worker TEXT,
    lease_until REAL,                   -- NULL when nobody holds it
    result TEXT                         -- NULL until one result is accepted
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value REAL NOT NULL);
"""


@dataclass(frozen=True)
class Lease:
    task_id: str
    payload: dict
    worker: str
    token: int


class RunStore:
    def __init__(self, path: Path | str, budget: float):
        # isolation_level=None: no hidden transactions. Write BEGIN IMMEDIATE yourself.
        self.db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT OR IGNORE INTO settings VALUES ('budget', ?)", (budget,))

    def submit(self, task_id: str, payload: dict, cost: float) -> None:
        """Submitting the same id twice is harmless."""
        self.db.execute("INSERT OR IGNORE INTO tasks (id, payload, cost) VALUES (?, ?, ?)",
                        (task_id, json.dumps(payload), cost))

    def claim(self, worker: str, now: float, lease_seconds: float) -> Lease | None:
        """Lease one task that is unfinished and not currently leased, or return None.

        Every attempt costs money, including ones that crashed: total spend is the sum of
        cost * token over all tasks. Never grant a lease that would take it over budget.
        Two workers calling this at the same instant must not get the same task.
        """
        raise NotImplementedError("Anthony")

    def heartbeat(self, lease: Lease, now: float, lease_seconds: float) -> bool:
        """Extend the lease. False if it was lost, which tells the worker to stop."""
        raise NotImplementedError("Anthony")

    def complete(self, lease: Lease, result: dict, now: float) -> bool:
        """Record the result. False, changing nothing, if this lease is no longer the current one.

        Think about: a worker whose lease expired, but whose task nobody else has taken yet.
        Accepting that result is safe. Why?
        """
        raise NotImplementedError("Anthony")

    def spent(self) -> float:
        return self.db.execute("SELECT COALESCE(SUM(cost * token), 0) FROM tasks").fetchone()[0]

    def results(self) -> dict:
        rows = self.db.execute("SELECT id, result FROM tasks WHERE result IS NOT NULL")
        return {i: json.loads(r) for i, r in rows}
