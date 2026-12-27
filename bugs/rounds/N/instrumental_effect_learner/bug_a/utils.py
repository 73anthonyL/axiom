import numpy as np


def check_treatment_vector(treatment, control_name=None):
    """Assert that *treatment* has at least two unique levels.

    Args:
        treatment (np.array): a treatment vector.
        control_name (str or int, optional): name of the control group.
    """
    n_unique_treatments = np.unique(treatment).shape[0]
    assert n_unique_treatments > 1, "Treatment vector must have at least two levels."
    if control_name is not None:
        assert (
            control_name in treatment
        ), "Control group level {} not found in treatment vector.".format(control_name)


def check_p_conditions(p, t_groups):
    """Validate that propensity scores p lie strictly within (0, 1).

    Args:
        p (dict): propensity scores.
        t_groups (np.ndarray): unique non-control treatment group labels.
    """
    eps = np.finfo(float).eps

    for t_name in t_groups:
        p_np = p[t_name]
        assert (0 + eps < p_np).all() and (
            p_np < 1 - eps
        ).all(), "The values of p should lie within the (0, 1) interval."
