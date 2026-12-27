"""Classification by comparing the effects of answers that were only encouraged.

Every class is judged in a randomised encouragement trial on the training rows. A coin decides
whether a row is assigned to the answer "this is the class". An assigned row takes the answer more
often than an unassigned one, but whether it does also depends on the true label, so the answers
actually taken are confounded and the coin is the instrument. The outcome is 1 if the answer taken
is right. The predicted class is the one with the largest effect of the answer.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from drivlearner import BaseDRIVLearner

# P(answer taken | assigned, label): the first entry is for rows of other classes
TAKE_ASSIGNED = np.array([0.6, 0.9])
TAKE_UNASSIGNED = np.array([0.1, 0.4])


def trial(is_class, rng):
    """Draw assignment, answer taken and outcome of the encouragement trial for one class."""
    assignment = rng.integers(0, 2, len(is_class))
    p_take = np.where(assignment == 1, TAKE_ASSIGNED[is_class], TAKE_UNASSIGNED[is_class])
    treatment = (rng.random(len(is_class)) < p_take).astype(int)
    outcome = (treatment == is_class).astype(float)
    return assignment, treatment, outcome


def take_up(X, assignment, treatment, arm, seed):
    """Cross-fitted probability of taking the answer in one assignment arm."""
    p = np.zeros(len(X))
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    for train, test in folds.split(X, 2 * assignment + treatment):
        rows = train[assignment[train] == arm]
        model = LogisticRegression(alpha=10.0, max_iter=200).fit(X[rows], treatment[rows])
        p[test] = model.predict_proba(X[test])[:, 1]
    return np.clip(p, 0.01, 0.99)


def pipeline(Xtr, ytr, Xte, yte, seed):
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    classes = np.unique(ytr)
    rng = np.random.default_rng(seed)

    effects = np.zeros((len(Xte), len(classes)))
    for j, c in enumerate(classes):
        assignment, treatment, outcome = trial((ytr == c).astype(int), rng)
        p = tuple(take_up(Xtr, assignment, treatment, arm, seed) for arm in (0, 1))
        pZ = np.full(len(Xtr), 0.5)
        learner = BaseDRIVLearner(learner=Ridge(alpha=10.0))
        learner.fit(Xtr, assignment, treatment, outcome, p=p, pZ=pZ, seed=seed)
        effects[:, j] = learner.predict(Xte)[:, 0]
    return float(np.mean(classes[effects.argmax(axis=1)] == yte))
