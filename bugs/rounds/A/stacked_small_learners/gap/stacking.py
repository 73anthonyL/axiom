"""Stacked generalisation over the base members."""
import numpy as np

from folds import stratified_folds, fold_splits
from members import NeighbourMember, ForestMember
from meta import LogisticCombiner


def to_features(P):
    """Log-probabilities are the inputs of the combiner."""
    return np.log(np.clip(P, 1e-4, 1.0))


class StackedEnsemble:
    def __init__(self, n_classes, n_folds, rng):
        self.n_classes = n_classes
        self.n_folds = n_folds
        self.rng = rng

    def _make_members(self):
        return [
            NeighbourMember(self.n_classes),
            ForestMember(self.n_classes, self.rng),
        ]

    def _out_of_fold(self, X, y):
        """Member predictions for every training row, made without that row."""
        C = self.n_classes
        n_members = len(self._make_members())
        oof = np.zeros((len(y), n_members * C))
        fold_of = stratified_folds(y, self.n_folds, self.rng)
        for fit_rows, held_rows in fold_splits(fold_of, self.n_folds):
            for m, member in enumerate(self._make_members()):
                member.fit(X[fit_rows], y[fit_rows])
                P = member.predict_proba(X[held_rows])
                oof[held_rows, m * C:(m + 1) * C] = to_features(P)
        return oof

    def fit(self, X, y):
        meta_inputs = self._out_of_fold(X, y)
        self.combiner = LogisticCombiner(self.n_classes).fit(meta_inputs, y)
        # members used at prediction time see the whole training split
        self.members = [m.fit(X, y) for m in self._make_members()]
        return self

    def predict(self, X):
        F = np.hstack([to_features(m.predict_proba(X)) for m in self.members])
        return self.combiner.predict(F)
