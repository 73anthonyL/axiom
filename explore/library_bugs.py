"""EXPLORATORY: one-line bugs inside a private copy of scikit-learn. The pipeline itself is right.

    library_bugs.py plant DIR     make one patched copy per bug, one clean, and one with all six
    library_bugs.py measure       (run with PYTHONPATH at a copy) effect on real data, and probes
"""

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
NN, PRE = "neural_network/", "preprocessing/"
BUGS = {
    "relu_derivative": (NN + "_base.py", "    delta[Z == 0] = 0\n", "    delta[Z < 0] = 0\n"),
    "adam_correction": (NN + "_stochastic_optimizers.py",
                        "            * np.sqrt(1 - self.beta_2**self.t)\n",
                        "            * (1 - self.beta_2**self.t)\n"),
    "variance_scale": (PRE + "_data.py", "                xp.sqrt(self.var_), copy=False,",
                       "                self.var_, copy=False,"),
    "init_precedence": (NN + "_multilayer_perceptron.py",
                        "np.sqrt(factor / (fan_in + fan_out))",
                        "np.sqrt(factor / fan_in + fan_out)"),
    "alpha_dropped": (NN + "_multilayer_perceptron.py",
                      "coef_grads[layer] += self.alpha * self.coefs_[layer]",
                      "coef_grads[layer] += self.coefs_[layer]"),
    "predict_no_relu": (NN + "_multilayer_perceptron.py", None, None),
}


def patch(root: Path, name: str) -> None:
    file, old, new = BUGS[name]
    p = root / "sklearn" / file
    t = p.read_text()
    if name == "predict_no_relu":  # only the prediction-time forward pass, not the training one
        head, tail = t.split("def _forward_pass_fast", 1)
        old, new = "if i != self.n_layers_ - 2:", "if i > self.n_layers_ - 2:"
        assert tail.count(old) == 1, tail.count(old)
        p.write_text(head + "def _forward_pass_fast" + tail.replace(old, new))
        return
    assert t.count(old) == 1, (name, t.count(old))
    p.write_text(t.replace(old, new))


def plant(out: Path) -> None:
    import sklearn

    src = Path(sklearn.__file__).parent
    for v in ("clean", *BUGS, "all"):
        (out / v).mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-Rc", str(src), str(out / v / "sklearn")], check=True)
        for b in BUGS if v == "all" else [v] if v in BUGS else []:
            patch(out / v, b)


def pipe(Xtr, ytr, Xte, yte, seed):
    import warnings

    from sklearn.metrics import accuracy_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    warnings.simplefilter("ignore")
    scaler = StandardScaler().fit(Xtr)
    model = MLPClassifier((32,), learning_rate_init=5e-3, batch_size=64, max_iter=30, alpha=0.0,
                          tol=0.0, n_iter_no_change=1000, random_state=seed)
    model.fit(scaler.transform(Xtr), ytr)
    return float(accuracy_score(yte, model.predict(scaler.transform(Xte))))


def measure() -> None:
    import numpy as np
    import sklearn

    from axiom.pipeline import load_task
    from axiom.probes import PROBES, passed, run_probe

    real = {d: float(np.mean([pipe(*load_task(d), s) for s in range(3)]))
            for d in ("vehicle", "satimage", "phoneme", "segment")}
    probes = {p: [round(run_probe(p, pipe, s), 3) for s in range(3)] for p in PROBES}
    print(json.dumps(dict(sklearn=sklearn.__file__, real=real, probes=probes, failed=[
        p for p, v in probes.items() if not all(passed(p, x) for x in v)])))


if __name__ == "__main__":
    plant(Path(sys.argv[2])) if sys.argv[1] == "plant" else measure()
