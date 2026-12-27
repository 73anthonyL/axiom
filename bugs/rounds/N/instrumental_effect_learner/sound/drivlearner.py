from copy import deepcopy

import numpy as np
from sklearn.model_selection import KFold

from utils import (
    check_treatment_vector,
    check_p_conditions,
)


class BaseDRIVLearner:
    """A parent class for DRIV-learner regressor classes.

    A DRIV-learner estimates endogenous treatment effects for compliers with machine learning models.

    Details of DR-learner are available at Kennedy (2020).
    The DR moment condition for LATE comes from Chernozhukov et al (2018).

    The assignment must never make the treatment less likely: P(W=1|Z=1,X) >= P(W=1|Z=0,X). The
    estimated share of compliers, the difference between the two, is clipped to at least 0.001.

    The treatment effect model is weighted by the squared share of compliers, like ``IntentToTreatDRIV``
    of EconML with ``opt_reweighted=True``. This is efficient if the model can represent the effect. If it
    cannot, the model is the best fit for the weighted population, where units with a larger share of
    compliers count more, instead of for all units equally.
    """

    def __init__(
        self,
        learner=None,
        control_outcome_learner=None,
        treatment_outcome_learner=None,
        treatment_effect_learner=None,
        control_name=0,
    ):
        """Initialize a DR-learner.

        Args:
            learner (optional): a model to estimate outcomes and treatment effects in both the control and treatment
                groups
            control_outcome_learner (optional): a model to estimate outcomes in the control group
            treatment_outcome_learner (optional): a model to estimate outcomes in the treatment group
            treatment_effect_learner (optional): a model to estimate treatment effects in the treatment group. It needs
                to take `sample_weight` as an input argument in `fit()`.
            control_name (str or int, optional): name of control group
        """
        assert (learner is not None) or (
            (control_outcome_learner is not None)
            and (treatment_outcome_learner is not None)
            and (treatment_effect_learner is not None)
        )

        if control_outcome_learner is None:
            self.model_mu_c = deepcopy(learner)
        else:
            self.model_mu_c = control_outcome_learner

        if treatment_outcome_learner is None:
            self.model_mu_t = deepcopy(learner)
        else:
            self.model_mu_t = treatment_outcome_learner

        if treatment_effect_learner is None:
            self.model_tau = deepcopy(learner)
        else:
            self.model_tau = treatment_effect_learner

        self.control_name = control_name

    def fit(self, X, assignment, treatment, y, p, pZ, seed=None):
        """Fit the inference model.

        Args:
            X (np.matrix or np.array or pd.Dataframe): a feature matrix
            assignment (np.array or pd.Series): a (0,1)-valued assignment vector. The assignment is the
                instrumental variable that does not depend on unknown confounders. The assignment status
                influences treatment in a monotonic way, i.e. one can only be more likely to take the
                treatment if assigned.
            treatment (np.array or pd.Series): a treatment vector
            y (np.array or pd.Series): an outcome vector
            p (2-tuple of np.ndarray): The first (second) element corresponds to
                unassigned (assigned) units. Each is an array of propensity scores of float (0,1).
            pZ (np.array): an array of assignment probability of float (0,1)
            seed (int): random seed for cross-fitting
        """
        check_treatment_vector(treatment, self.control_name)
        self.t_groups = np.unique(treatment[treatment != self.control_name])
        self.t_groups.sort()
        self._classes = {group: i for i, group in enumerate(self.t_groups)}

        # The estimator splits the data into 3 partitions for cross-fit on the propensity score estimation,
        # the outcome regression, and the treatment regression on the doubly robust estimates. The use of
        # the partitions is rotated so we do not lose on the sample size.  We do not cross-fit the assignment
        # score estimation as the assignment process is usually simple.
        cv = KFold(n_splits=3, shuffle=True, random_state=seed)
        split_indices = [index for _, index in cv.split(y)]

        self.models_mu_c = {
            group: [
                deepcopy(self.model_mu_c),
                deepcopy(self.model_mu_c),
                deepcopy(self.model_mu_c),
            ]
            for group in self.t_groups
        }
        self.models_mu_t = {
            group: [
                deepcopy(self.model_mu_t),
                deepcopy(self.model_mu_t),
                deepcopy(self.model_mu_t),
            ]
            for group in self.t_groups
        }
        self.models_tau = {
            group: [
                deepcopy(self.model_tau),
                deepcopy(self.model_tau),
                deepcopy(self.model_tau),
            ]
            for group in self.t_groups
        }

        for ifold in range(3):
            outcome_idx = split_indices[(ifold + 1) % 3]
            tau_idx = split_indices[(ifold + 2) % 3]

            treatment_out, treatment_tau = (
                treatment[outcome_idx],
                treatment[tau_idx],
            )
            assignment_out, assignment_tau = (
                assignment[outcome_idx],
                assignment[tau_idx],
            )
            y_out, y_tau = y[outcome_idx], y[tau_idx]
            X_out, X_tau = X[outcome_idx], X[tau_idx]
            pZ_tau = pZ[tau_idx]

            cur_p_0 = {self.t_groups[0]: p[0][tau_idx]}
            check_p_conditions(cur_p_0, self.t_groups)

            cur_p_1 = {self.t_groups[0]: p[1][tau_idx]}
            check_p_conditions(cur_p_1, self.t_groups)

            for group in self.t_groups:
                mask = (treatment_out == group) | (treatment_out == self.control_name)
                mask_1, mask_0 = (
                    mask & (assignment_out == 1),
                    mask & (assignment_out == 0),
                )
                self.models_mu_c[group][ifold].fit(X_out[mask_0], y_out[mask_0])
                self.models_mu_t[group][ifold].fit(X_out[mask_1], y_out[mask_1])

            for group in self.t_groups:
                mask = (treatment_tau == group) | (treatment_tau == self.control_name)
                treatment_filt = treatment_tau[mask]
                X_filt = X_tau[mask]
                y_filt = y_tau[mask]
                w_filt = (treatment_filt == group).astype(int)
                p_1_filt = cur_p_1[group][mask]
                p_0_filt = cur_p_0[group][mask]
                z_filt = assignment_tau[mask]
                pZ_filt = pZ_tau[mask]
                mu_t = self.models_mu_t[group][ifold].predict(X_filt)
                mu_c = self.models_mu_c[group][ifold].predict(X_filt)
                # Effects of the assignment on the outcome and on the treatment,
                # each corrected with the residuals of the unit's own arm.
                dr_y = (
                    z_filt * (y_filt - mu_t) / pZ_filt
                    - (1 - z_filt) * (y_filt - mu_c) / (1 - pZ_filt)
                    + mu_t
                    - mu_c
                )
                dr_w = (
                    z_filt * (w_filt - p_1_filt) / pZ_filt
                    - (1 - z_filt) * (w_filt - p_0_filt) / (1 - pZ_filt)
                    + p_1_filt
                    - p_0_filt
                )
                # Estimated shares can cross, so keep them positive; the squared
                # weight makes the affected rows negligible.
                compliance = np.maximum(p_1_filt - p_0_filt, 1e-3)
                weight = compliance**2
                tau_init = np.average(dr_y, weights=compliance) / np.average(
                    dr_w, weights=compliance
                )
                pseudo_outcome = tau_init + (dr_y - tau_init * dr_w) / compliance
                self.models_tau[group][ifold].fit(
                    X_filt, pseudo_outcome, sample_weight=weight
                )

    def predict(self, X):
        """Predict treatment effects.

        Args:
            X (np.matrix or np.array or pd.Dataframe): a feature matrix
        Returns:
            (numpy.ndarray): Predictions of treatment effects for compliers, i.e. those individuals
                who take the treatment only if they are assigned.
        """
        te = np.zeros((X.shape[0], self.t_groups.shape[0]))

        for i, group in enumerate(self.t_groups):
            models_tau = self.models_tau[group]
            _te = np.r_[[model.predict(X) for model in models_tau]].mean(axis=0)
            te[:, i] = np.ravel(_te)

        return te
