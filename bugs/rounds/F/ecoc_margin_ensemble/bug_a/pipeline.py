"""Error-correcting output codes over margin classifiers on random Fourier features."""
import numpy as np

from checks import check_task
from config import Config
from ensemble import CodeEnsemble
from features import FourierMap, median_distance
from scaling import apply_scaling, fit_scaling


def with_bias(Phi):
    return np.hstack([Phi, np.ones((len(Phi), 1), dtype=Phi.dtype)])


def pipeline(Xtr, ytr, Xte, yte, seed) -> float:
    cfg = Config().validate()
    rng = np.random.default_rng(seed)
    Xtr, ytr, Xte, yte = check_task(Xtr, ytr, Xte, yte)

    mean, scale = fit_scaling(Xtr)
    Ztr = apply_scaling(Xtr, mean, scale, cfg.clip_value)
    Zte = apply_scaling(Xte, mean, scale, cfg.clip_value)

    sigma = median_distance(Ztr, cfg.bandwidth_sample, rng)
    fmap = FourierMap(Ztr.shape[1], cfg.n_features, sigma, rng)

    n_classes = max(2, int(ytr.max()) + 1)
    ensemble = CodeEnsemble(n_classes, cfg, rng)
    ensemble.fit(with_bias(fmap(Ztr)), ytr)

    predicted = ensemble.predict(with_bias(fmap(Zte)))
    return float(np.mean(predicted == yte))
