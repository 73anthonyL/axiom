"""Limited-memory BFGS with a weak Wolfe line search."""

from collections import deque

import numpy as np

MEMORY = 10
SUFFICIENT_DECREASE = 1e-4
CURVATURE = 0.9
MAX_TRIALS = 25


def two_loop(grad, pairs):
    """Approximate inverse Hessian times grad, from the stored (s, y) pairs."""
    q = grad.copy()
    alphas = []
    for s, y, rho in reversed(pairs):
        a = rho * (s @ q)
        q -= a * y
        alphas.append(a)
    if pairs:
        s, y, _ = pairs[-1]
        q *= (s @ y) / (y @ y)
    for (s, y, rho), a in zip(pairs, reversed(alphas)):
        q += (a - rho * (y @ q)) * s
    return q


def wolfe_search(f, w, value, grad, direction, t):
    """Step length by bracketing and bisection, starting from t.

    Returns (t, value, gradient) at the accepted point, or None if no trial
    step lowers the function enough.
    """
    slope = grad @ direction
    low, high = 0.0, np.inf
    accepted = None
    for _ in range(MAX_TRIALS):
        new_value, new_grad = f(w + t * direction)
        if new_value > value + SUFFICIENT_DECREASE * t * slope:
            high = t
        else:
            accepted = (t, new_value, new_grad)
            if new_grad @ direction >= CURVATURE * slope:
                break
            low = t
        t = 2.0 * low if np.isinf(high) else 0.5 * (low + high)
    return accepted


def minimise(f, w, max_iter, tol):
    """Minimise f, which returns (value, gradient), starting from w."""
    pairs = deque(maxlen=MEMORY)
    value, grad = f(w)
    for _ in range(max_iter):
        if np.abs(grad).max() < tol:
            break
        direction = -two_loop(grad, pairs)
        first_t = 1.0 if pairs else min(1.0, 1.0 / np.linalg.norm(grad))
        found = wolfe_search(f, w, value, grad, direction, first_t)
        if found is None:
            break
        t, value, new_grad = found
        s, y = t * direction, new_grad - grad
        if s @ y > 1e-12:
            pairs.append((s, y, 1.0 / (s @ y)))
        w, grad = w + s, new_grad
    return w
