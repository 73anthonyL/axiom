"""Entry point: scale, map to random features, sample, predict, score."""
import numpy as np

from columns import ColumnScaler
from fourier import RandomFourierMap, kernel_lengthscale
from gibbs import run_chain
from hyper import DEFAULT
from inputs import make_split
from predictive import accuracy, predictive_probabilities


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    """Return plain test accuracy of the posterior predictive classifier."""
    hyper = DEFAULT
    rng = np.random.default_rng(seed)
    data = make_split(Xtr, ytr, Xte, yte)

    scaler = ColumnScaler().fit(data.Xtr)
    Ztr, Zte = scaler.transform(data.Xtr), scaler.transform(data.Xte)

    lengthscale = kernel_lengthscale(Ztr, hyper.lengthscale_factor)
    features = RandomFourierMap(Ztr.shape[1], hyper.n_features, lengthscale, rng)
    Phi_tr, Phi_te = features(Ztr), features(Zte)

    samples, _ = run_chain(Phi_tr, data.ytr, data.n_classes, hyper, rng)
    return accuracy(predictive_probabilities(Phi_te, samples), data.yte)
