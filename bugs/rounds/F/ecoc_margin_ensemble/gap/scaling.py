"""Standardisation fitted on the training rows, with clipping of extreme values."""
import numpy as np


def fit_scaling(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    flat = std <= 1e-12 * np.maximum(1.0, np.abs(mean))
    scale = np.where(flat, 1.0, std)
    return mean, scale


def apply_scaling(X, mean, scale, clip_value):
    return np.clip((X - mean) / scale, -clip_value, clip_value)
