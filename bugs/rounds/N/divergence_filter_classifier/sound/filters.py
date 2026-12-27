"""Filter feature selection methods for uplift modeling.

.. note::
    The divergence-based filters (:func:`FilterSelect.filter_D` -- ``KL``, ``ED``,
    ``Chi``) require a **binary** outcome (values in ``{0, 1}``) and raise
    ``ValueError`` otherwise.
"""

import numpy as np

from binning import qcut

_DIVERGENCE_METHODS = ("KL", "ED", "Chi")


def _check_binary_outcome(y, y_name="y"):
    """Validate that an outcome column is binary (values in ``{0, 1}``).

    The divergence-based (``filter_D``: KL / ED / Chi) filters model a binary
    conversion outcome. A continuous or multi-class outcome silently yields
    meaningless statistics, so fail fast with a clear message.

    Args:
        y (array-like): outcome values.
        y_name (str): outcome column name, used in the error message.

    Raises:
        ValueError: if ``y`` is empty or contains any value other than 0 or 1.
    """
    y = np.asarray(y)
    if np.issubdtype(y.dtype, np.floating):
        y = y[~np.isnan(y)]
    unique_values = set(np.unique(y).tolist())
    if not unique_values or not unique_values.issubset({0, 1}):
        raise ValueError(
            "Outcome column '{}' must be binary (values in {{0, 1}}) for this "
            "filter, but found {}.".format(
                y_name, sorted(unique_values)[:10]
            )
        )


class FilterSelect:
    """A class for feature importance methods."""

    @staticmethod
    def _GetNodeSummary(
        data,
        experiment_group_column="treatment_group_key",
        y_name="conversion",
        smooth=True,
    ):
        """
        To count the conversions and get the probabilities by treatment groups. This function comes from the uplift
        tree algorithm, that is used for tree node split evaluation.

        Parameters
        ----------
        data : dict of arrays
            The columns that contain all the data (in the current "node").
        experiment_group_column : str
            Treatment indicator column name.
        y_name : str
            Label indicator column name.
        smooth : bool
            Smooth label count by adding 1 in case certain labels do not occur
            naturally with a treatment. Prevents zero divisions.

        Returns
        -------
        results : dict
            Counts of conversions by treatment groups, of the form:
            {'control': {0: 10, 1: 8}, 'treatment1': {0: 5, 1: 15}}
        nodeSummary: dict
            Probability of conversion and group size by treatment groups, of
            the form:
            {'control': [0.490, 500], 'treatment1': [0.584, 500]}
        """

        # Note: results and nodeSummary are both dict with treatment_group_key
        # as the key.  So we can compute the treatment effect and/or
        # divergence easily.

        # Counts of conversions by treatment group
        treatment_group_keys = np.unique(data[experiment_group_column]).tolist()
        y_name_keys = np.unique(data[y_name]).tolist()

        results = {}
        for ti in treatment_group_keys:
            y_group = data[y_name][data[experiment_group_column] == ti]
            results.update({ti: {}})
            for ci in y_name_keys:
                count = int(np.sum(y_group == ci))
                if smooth:
                    results[ti].update({ci: count if count > 0 else 1})
                else:
                    results[ti].update({ci: count})

        # Probability of conversion and group size by treatment group
        nodeSummary = {}
        for treatment_group_key in results:
            n_1 = results[treatment_group_key].get(1, 0)
            n_total = results[treatment_group_key].get(1, 0) + results[
                treatment_group_key
            ].get(0, 0)
            y_mean = 1.0 * n_1 / n_total
            nodeSummary[treatment_group_key] = [y_mean, n_total]

        return results, nodeSummary

    # Divergence-related functions, from upliftpy
    @staticmethod
    def _kl_divergence(pk, qk):
        """
        Calculate KL Divergence for binary classification.

        Args:
            pk (float): Probability of class 1 in treatment group
            qk (float): Probability of class 1 in control group
        """
        # Identical arms have no divergence. This is checked before the clamp
        # below, which would otherwise move qk away from pk and report a
        # difference between two arms that behaved the same. It is also the only
        # way pk reaches 0 or 1 through filter_D: _GetNodeSummary smooths a
        # missing count to 1, so a degenerate pk means the whole bin is
        # degenerate and qk holds the same value.
        if pk == qk:
            return 0.0

        eps = 0.1**6
        if qk < eps:
            qk = eps
        elif qk > 1 - eps:
            qk = 1 - eps

        # pk = 0 and pk = 1 send one of the two terms to 0 * log(0), which numpy
        # evaluates as NaN rather than the 0 the limit gives. Take the limits
        # directly.
        if pk == 0:
            S = -np.log(1 - qk)
        elif pk == 1:
            S = -np.log(qk)
        else:
            S = pk * np.log(pk / qk) + (1 - pk) * np.log((1 - pk) / (1 - qk))
        return S

    def _evaluate_KL(self, nodeSummary, control_group="control"):
        """
        Calculate the multi-treatment unconditional D (one node)
        with KL Divergence as split Evaluation function.

        Args:
            nodeSummary (dict): a dictionary containing the statistics for a tree node sample
            control_group (string, optional, default='control'): the name for control group

        Notes
        -----
        The function works for more than one non-control treatment groups.
        """
        if control_group not in nodeSummary:
            return 0
        pc = nodeSummary[control_group][0]
        d_res = 0
        for treatment_group in nodeSummary:
            if treatment_group != control_group:
                d_res += self._kl_divergence(nodeSummary[treatment_group][0], pc)
        return d_res

    @staticmethod
    def _evaluate_ED(nodeSummary, control_group="control"):
        """
        Calculate the multi-treatment unconditional D (one node)
        with Euclidean Distance as split Evaluation function.

        Args:
            nodeSummary (dict): a dictionary containing the statistics for a tree node sample
            control_group (string, optional, default='control'): the name for control group
        """
        if control_group not in nodeSummary:
            return 0
        pc = nodeSummary[control_group][0]
        d_res = 0
        for treatment_group in nodeSummary:
            if treatment_group != control_group:
                d_res += 2 * (nodeSummary[treatment_group][0] - pc) ** 2
        return d_res

    @staticmethod
    def _evaluate_Chi(nodeSummary, control_group="control"):
        """
        Calculate the multi-treatment unconditional D (one node)
        with Chi-Square as split Evaluation function.

        Args:
            nodeSummary (dict): a dictionary containing the statistics for a tree node sample
            control_group (string, optional, default='control'): the name for control group
        """
        if control_group not in nodeSummary:
            return 0
        pc = nodeSummary[control_group][0]
        d_res = 0
        for treatment_group in nodeSummary:
            if treatment_group != control_group:
                d_res += (nodeSummary[treatment_group][0] - pc) ** 2 / max(
                    0.1**6, pc
                ) + (nodeSummary[treatment_group][0] - pc) ** 2 / max(0.1**6, 1 - pc)
        return d_res

    def _filter_D_one_feature(
        self,
        data,
        feature_name,
        y_name,
        n_bins=10,
        method="KL",
        control_group="control",
        experiment_group_column="treatment_group_key",
    ):
        """
        Calculate the chosen divergence measure for one feature.

        Args:
            data (dict of arrays): columns containing outcome, features, and experiment group
            feature_name (string): feature name, as one column in the data
            y_name (string): name of the outcome variable
            method (string, optional, default = 'KL'): taking one of the following values {'KL', 'ED', 'Chi'}
                The feature selection method to be used to rank the features.
                'KL', 'ED', 'Chi' for bin-based uplift filter methods, KL divergence, Euclidean distance,
                Chi-Square respectively
            experiment_group_column (string, optional, default = 'treatment_group_key'): the experiment column name in
                the data, which contains the treatment and control assignment label
            control_group (string, optional, default = 'control'): name for control group, value in the experiment
                group column
            n_bins (int, optional, default = 10): number of bins to be used for bin-based uplift filter methods.
                A feature with at most n_bins distinct values gets one bin per value

        Returns:
            d_res : float
                the divergence gained by the bins of the feature
        """
        # [TODO] Application to categorical features

        if method == "KL":
            evaluationFunction = self._evaluate_KL
        elif method == "ED":
            evaluationFunction = self._evaluate_ED
        elif method == "Chi":
            evaluationFunction = self._evaluate_Chi
        else:
            raise ValueError(
                "method must be one of {}, got {!r}".format(_DIVERGENCE_METHODS, method)
            )

        totalSize = len(data[y_name])

        x = data[feature_name]

        values, x_bin = np.unique(x, return_inverse=True)
        if len(values) > n_bins:
            # drop duplicate edges in pq.cut result to avoid issues
            x_bin = qcut(x, n_bins)

        d_children = 0

        for i_bin in range(np.nanmax(x_bin).astype(int) + 1):  # range(n_bins):
            nodeSummary = self._GetNodeSummary(
                data={
                    column: data[column][x_bin == i_bin]
                    for column in (experiment_group_column, y_name)
                },
                experiment_group_column=experiment_group_column,
                y_name=y_name,
            )[1]
            nodeScore = evaluationFunction(nodeSummary, control_group=control_group)
            nodeSize = sum([x[1] for x in list(nodeSummary.values())])
            d_children += nodeScore * nodeSize / totalSize

        parentNodeSummary = self._GetNodeSummary(
            data=data, experiment_group_column=experiment_group_column, y_name=y_name
        )[1]
        d_parent = evaluationFunction(parentNodeSummary, control_group=control_group)

        d_res = d_children - d_parent

        return d_res

    def filter_D(
        self,
        data,
        features,
        y_name,
        n_bins=10,
        method="KL",
        control_group="control",
        experiment_group_column="treatment_group_key",
    ):
        """
        Rank features based on the chosen divergence measure.

        Args:
            data (dict of arrays): columns containing outcome, features, and experiment group
            features (list of string): list of feature names, that are columns in the data
            y_name (string): name of the outcome variable
            method (string, optional, default = 'KL'): taking one of the following values {'KL', 'ED', 'Chi'}
                The feature selection method to be used to rank the features.
                'KL', 'ED', 'Chi' for bin-based uplift filter methods, KL divergence, Euclidean distance, Chi-Square
                respectively
            experiment_group_column (string, optional, default = 'treatment_group_key'): the experiment column name in
                the data, which contains the treatment and control assignment label
            control_group (string, optional, default = 'control'): name for control group, value in the experiment
                group column
            n_bins (int, optional, default = 10): number of bins to be used for bin-based uplift filter methods.
                A feature with at most n_bins distinct values gets one bin per value

        Returns:
            all_result : list of tuples
                pairs of feature name and score, the best feature first
        """

        if method not in _DIVERGENCE_METHODS:
            raise ValueError(
                "method must be one of {}, got {!r}".format(_DIVERGENCE_METHODS, method)
            )

        _check_binary_outcome(data[y_name], y_name)

        all_result = []

        for x_name_i in features:
            one_result = self._filter_D_one_feature(
                data=data,
                feature_name=x_name_i,
                y_name=y_name,
                n_bins=n_bins,
                method=method,
                control_group=control_group,
                experiment_group_column=experiment_group_column,
            )
            all_result.append((x_name_i, one_result))

        all_result = sorted(all_result, key=lambda pair: pair[1], reverse=True)

        return all_result
