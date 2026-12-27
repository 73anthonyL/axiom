"""Infer the cause of a miss, and choose which check to buy next.

Every training case is a "particle": one concrete hypothesis (a cause at one severity on one
dataset) that predicts a distribution for each check. The posterior over causes is the summed
weight of the particles with that cause. Repeats of a check share the particle's mean, so
reruns are not mistaken for independent evidence about the cause.

Particles never come from the dataset being diagnosed.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .checks import ACTIONS, COSTS, MAX_REPS, feature
from .pipeline import CAUSES

T_DF = 4  # heavy tails, so one odd result cannot rule a cause out
C, A = len(CAUSES), len(ACTIONS)
RERUN = ACTIONS.index("RERUN")
COST = np.array([COSTS[a] for a in ACTIONS])
REPS = np.array([MAX_REPS[a] for a in ACTIONS])


@dataclass
class Table:
    """Cases as arrays. obs[case, action, rep] is NaN past the action's repeat limit."""

    ids: list
    dataset: np.ndarray
    cause: np.ndarray
    first: np.ndarray
    lo: np.ndarray  # a first result between lo and hi would not have been a miss
    hi: np.ndarray
    scorer_wrong: np.ndarray
    obs: np.ndarray


def to_table(rows) -> Table:
    from .cases import tolerance

    rows = [r for r in rows if not r.get("no_miss")]
    obs = np.full((len(rows), A, REPS.max()), np.nan)
    first, lo, hi = (np.zeros(len(rows)) for _ in range(3))
    for i, r in enumerate(rows):
        k = (r["claim"], r["claim_sd"], r["chance"])
        for a, name in enumerate(ACTIONS):
            obs[i, a, : REPS[a]] = feature(name, r["results"][name], *k)
        tol = tolerance(r["claim_sd"])
        first[i] = feature("RERUN", r["first"], *k)
        lo[i], hi[i] = (feature("RERUN", r["claim"] + s * tol, *k) for s in (-1, 1))
    return Table([r["id"] for r in rows], np.array([r["dataset"] for r in rows]),
                 np.array([CAUSES.index(r["cause"]) for r in rows]), first, lo, hi,
                 np.array([r["scorer_wrong"] for r in rows]), obs)


def log_t(x, mean, sd):
    """Student-t log density, up to a constant shared by all particles."""
    return -np.log(sd) - (T_DF + 1) / 2 * np.log1p(((x - mean) / sd) ** 2 / T_DF)


class Model:
    """Particles from the given training rows of a table."""

    def __init__(self, table: Table, train: np.ndarray):
        obs = table.obs[train]
        self.cause = table.cause[train]
        self.dataset = table.dataset[train]
        self.scorer_wrong = table.scorer_wrong[train]
        self.mean = np.nanmean(obs, axis=2)
        within = np.sqrt(np.nanmean(np.nanvar(obs, axis=2, ddof=1), axis=0))
        # Kernel width: how far apart neighbouring particles of one cause sit, per check.
        between = np.array([[self.mean[self.cause == c, a].std() if (self.cause == c).any() else 0
                             for a in range(A)] for c in range(C)])
        n = max(np.bincount(self.cause, minlength=C).mean(), 1)
        width = between[self.cause] * 1.06 * n ** (-1 / 5)
        self.sd = np.sqrt(within**2 + width**2 + 0.02**2)
        self.onehot = np.eye(C)[self.cause]
        # Equal prior mass per cause, whatever the case counts.
        self.log_prior = -np.log(np.bincount(self.cause, minlength=C)[self.cause])

    def start(self, table: Table, i: int) -> np.ndarray:
        """Log weights after the free evidence: the first miss and the scorer unit test."""
        from scipy.stats import t as student

        m, s = self.mean[:, RERUN], self.sd[:, RERUN]
        hit = student.cdf((table.hi[i] - m) / s, T_DF) - student.cdf((table.lo[i] - m) / s, T_DF)
        # Every case was selected for missing, so condition on that.
        lw = self.log_prior + log_t(table.first[i], m, s) - np.log(np.maximum(1 - hit, 1e-3))
        return lw + np.where(self.scorer_wrong == table.scorer_wrong[i], 0.0, -50.0)

    def update(self, lw, action: int, x: float) -> np.ndarray:
        return lw + log_t(x, self.mean[:, action], self.sd[:, action])

    def posterior(self, lw) -> np.ndarray:
        w = np.exp(lw - lw.max(axis=-1, keepdims=True))
        p = w @ self.onehot
        return p / p.sum(axis=-1, keepdims=True)

    def expected_gain(self, lw, action: int, rng, draws: int = 48) -> float:
        """Expected drop in entropy over causes from running this check once."""
        w = np.exp(lw - lw.max())
        cdf = np.cumsum(w / w.sum())
        j = np.minimum(np.searchsorted(cdf, (np.arange(draws) + rng.random()) / draws), len(w) - 1)
        x = self.mean[j, action] + self.sd[j, action] * rng.standard_t(T_DF, draws)
        after = self.posterior(lw + log_t(x[:, None], self.mean[:, action], self.sd[:, action]))
        return float(entropy(self.posterior(lw)) - entropy(after).mean())


def entropy(p) -> np.ndarray:
    return -(p * np.log(np.maximum(p, 1e-12))).sum(axis=-1)


def run_adaptive(model: Model, table: Table, i: int, budget: int, rng) -> tuple:
    """Buy the affordable check with the best expected gain per unit cost until broke."""
    lw, used, path = model.start(table, i), np.zeros(A, int), []
    while True:
        left = budget - sum(COST[a] for a in path)
        options = [a for a in range(A) if COST[a] <= left and used[a] < REPS[a]]
        if not options:
            return model.posterior(lw), path
        a = max(options, key=lambda a: model.expected_gain(lw, a, rng) / COST[a])
        lw = model.update(lw, a, table.obs[i, a, used[a]])
        used[a] += 1
        path.append(a)


def run_random(model: Model, table: Table, i: int, budget: int, rng) -> np.ndarray:
    lw, used, left = model.start(table, i), np.zeros(A, int), budget
    while options := [a for a in range(A) if COST[a] <= left and used[a] < REPS[a]]:
        a = options[rng.integers(len(options))]
        lw = model.update(lw, a, table.obs[i, a, used[a]])
        used[a] += 1
        left -= COST[a]
    return model.posterior(lw)


def checklists(budget: int) -> np.ndarray:
    """Every way to spend exactly the budget, as repeat counts per check.

    Order does not matter without early stopping: the posterior depends only on the counts.
    """
    ranges = [range(min(REPS[a], budget // COST[a]) + 1) for a in range(A)]
    return np.array([c for c in itertools.product(*ranges) if np.dot(c, COST) == budget])


def cumulative_loglik(model: Model, table: Table, i: int) -> np.ndarray:
    """[action, reps bought, particle] summed log likelihood, with 0 repeats at index 0."""
    ll = log_t(table.obs[i][:, :, None], model.mean.T[:, None, :], model.sd.T[:, None, :])
    out = np.zeros((A, REPS.max() + 1, model.mean.shape[0]))
    out[:, 1:] = np.cumsum(np.nan_to_num(ll), axis=1)
    return out


def run_checklists(model: Model, table: Table, i: int, counts: np.ndarray) -> np.ndarray:
    """Posterior for one case under each checklist: [checklist, cause]."""
    cum = cumulative_loglik(model, table, i)
    lw = model.start(table, i) + sum(cum[a, counts[:, a]] for a in range(A))
    return model.posterior(lw)
