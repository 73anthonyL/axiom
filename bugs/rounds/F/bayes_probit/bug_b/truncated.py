"""Draws from unit-variance normals truncated at zero."""
import numpy as np
from scipy.special import ndtr, ndtri

TINY = 1e-300


def sample_latents(mean, positive, rng):
    """Latent utilities of the Albert-Chib augmentation.

    Where `positive` is True the draw is from N(mean, 1) restricted to z > 0,
    elsewhere restricted to z < 0. Uses the inverse CDF, written so that the
    probability handed to ndtri stays in the accurate lower tail.
    """
    sign = np.where(positive, 1.0, -1.0)
    m = sign * mean
    u = 1.0 - rng.random(mean.shape)          # in (0, 1]
    q = np.clip(u * ndtr(m), TINY, 1.0 - 1e-16)
    draw = m - ndtri(q)                       # positive by construction
    return sign * np.maximum(draw, 0.0)
