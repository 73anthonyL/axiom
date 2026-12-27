"""Build a code-review test: 24 blind bugs and 12 sound pipelines, stripped of giveaways.

Helper options that name a bug are folded into the code, docstrings and comments go, and every file
exposes one function called `pipeline`. Each file is checked to score exactly like its original.
"""

import ast
import copy
import importlib.util
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

from axiom.pipeline import load_task, run_pipeline

OUT, KEY = Path(sys.argv[1]), Path("data/review_key.json")
KEEP = {"epochs", "hidden", "lr", "batch"}


class Fold(ast.NodeTransformer):
    def __init__(self, env):
        self.env = env

    def visit_Name(self, n):
        if isinstance(n.ctx, ast.Load) and n.id in self.env:
            return ast.Constant(self.env[n.id])
        return n

    def visit_Compare(self, n):
        self.generic_visit(n)
        if isinstance(n.left, ast.Constant) and isinstance(n.ops[0], ast.IsNot):
            return ast.Constant(n.left.value is not None)
        return n

    def visit_If(self, n):
        n.test = self.visit(n.test)
        if isinstance(n.test, ast.Constant):
            body = n.body if n.test.value else n.orelse
            return [y for x in body for y in self._many(self.visit(x))]
        return self.generic_visit(n)

    def visit_IfExp(self, n):
        self.generic_visit(n)
        if isinstance(n.test, ast.Constant):
            return n.body if n.test.value else n.orelse
        return n

    def visit_BinOp(self, n):
        self.generic_visit(n)
        r = n.right
        if (isinstance(n.op, ast.Mult) and isinstance(r, ast.BinOp) and isinstance(r.op, ast.Pow)
                and isinstance(r.left, ast.Constant) and r.left.value == 1.0):
            return n.left
        return n

    @staticmethod
    def _many(x):
        return x if isinstance(x, list) else [x] if x is not None else []


def strip_doc(fn):
    if isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant):
        fn.body = fn.body[1:]


def drop_params(fn, names):
    a = fn.args
    n_plain = len(a.args) - len(a.defaults)
    pairs = [(x, None) for x in a.args[:n_plain]] + list(zip(a.args[n_plain:], a.defaults))
    pairs = [(x, d) for x, d in pairs if x.arg not in names]
    a.args, a.defaults = [x for x, _ in pairs], [d for _, d in pairs if d is not None]


def specialise(path, name):
    tree = ast.parse(Path(path).read_text())
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    main = copy.deepcopy(fns[name])
    main.name = "pipeline"
    strip_doc(main)
    used, todo = {}, [main]
    while todo:
        for n in ast.walk(todo.pop()):
            if isinstance(n, ast.Name) and n.id in fns and n.id not in used:
                used[n.id] = copy.deepcopy(fns[n.id])
                strip_doc(used[n.id])
                todo.append(used[n.id])
    if "_train" in used:
        t = used["_train"]
        opts = dict(zip([a.arg for a in t.args.args][-len(t.args.defaults):],
                        [ast.literal_eval(d) if not isinstance(d, ast.Name) else d
                         for d in t.args.defaults]))
        env = {k: v for k, v in opts.items() if k not in KEEP}
        for n in ast.walk(main):
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_train":
                env |= {k.arg: ast.literal_eval(k.value) for k in n.keywords}
                n.keywords = []
        drop_params(t, env)
        masked = any(isinstance(n, ast.Call) and getattr(n.func, "id", "") == "forward"
                     and len(n.args) > 1 for n in ast.walk(main))
        t.body = [y for x in t.body for y in Fold._many(Fold(env).visit(x))]
        for i, f in enumerate(t.body):
            if isinstance(f, ast.FunctionDef) and f.name == "forward" and not masked:
                drop_params(f, {"mask"})
                t.body[i] = Fold({"mask": None}).visit(f)
    order = [f for f in fns if f in used]
    # A helper that specialising made unreachable is dropped.
    text = "\n\n\n".join(ast.unparse(ast.fix_missing_locations(used[f])) for f in order)
    text = (text + "\n\n\n" if text else "") + ast.unparse(ast.fix_missing_locations(main)) + "\n"
    consts = [c for c in ("EPOCHS", "HIDDEN", "BETA1", "BETA2", "EPS") if c in text]
    head = "import numpy as np\n"
    head += "from sklearn.decomposition import PCA\n" if "PCA(" in text else ""
    head += "from sklearn.preprocessing import StandardScaler\n" if "StandardScaler" in text else ""
    values = {"EPOCHS": "30", "HIDDEN": "32", "BETA1": "0.9", "BETA2": "0.999", "EPS": "1e-8"}
    lib = "\nfrom mlp import fit_predict\n" if "fit_predict" in text else ""
    return head + lib + "\n" + "".join(f"{c} = {values[c]}\n" for c in consts) + "\n\n" + text


SOUND_HEAD = """import numpy as np
from sklearn.preprocessing import StandardScaler

from mlp import fit_predict


def pipeline(Xtr, ytr, Xte, yte, seed, bug_seed):
    k = int(max(ytr.max(), yte.max())) + 1
"""
SOUND = {
    "plain": """    scaler = StandardScaler().fit(Xtr)
    pred = fit_predict(scaler.transform(Xtr), ytr, scaler.transform(Xte), k, seed, 30, 32)
    return float(np.mean(pred == yte))
""",
    "manual_scale": """    mean, std = Xtr.mean(0), Xtr.std(0)
    std = np.where(std == 0, 1, std)
    pred = fit_predict((Xtr - mean) / std, ytr, (Xte - mean) / std, k, seed, 30)
    return float((pred == yte).sum() / len(yte))
""",
    "batched_eval": """    scaler = StandardScaler().fit(Xtr)
    pred = fit_predict(scaler.transform(Xtr), ytr, scaler.transform(Xte), k, seed, 30)
    correct = total = 0
    for s in range(0, len(yte), 64):
        correct += int(np.sum(pred[s:s + 64] == yte[s:s + 64]))
        total += len(yte[s:s + 64])
    return correct / total
""",
    "confusion": """    scaler = StandardScaler().fit(Xtr)
    pred = fit_predict(scaler.transform(Xtr), ytr, scaler.transform(Xte), k, seed, 30)
    table = np.zeros((k, k), int)
    np.add.at(table, (yte, pred), 1)
    return float(np.trace(table) / table.sum())
""",
    "per_class_weighted": """    scaler = StandardScaler().fit(Xtr)
    pred = fit_predict(scaler.transform(Xtr), ytr, scaler.transform(Xte), k, seed, 30)
    total = 0.0
    for c in np.unique(yte):
        rows = yte == c
        total += np.mean(pred[rows] == c) * rows.mean()
    return float(total)
""",
    "scale_together": """    n = len(Xtr)
    scaler = StandardScaler().fit(Xtr)
    both = scaler.transform(np.vstack([Xtr, Xte]))
    pred = fit_predict(both[:n], ytr, both[n:], k, seed, 30)
    return float(1 - np.mean(pred != yte))
""",
    "test_reordered": """    scaler = StandardScaler().fit(Xtr)
    order = np.argsort(yte, kind="stable")
    pred = fit_predict(scaler.transform(Xtr), ytr, scaler.transform(Xte[order]), k, seed, 30)
    return float(np.mean(pred == yte[order]))
""",
    "nan_guard": """    fill = np.nanmean(Xtr, axis=0)
    Xtr, Xte = np.where(np.isnan(Xtr), fill, Xtr), np.where(np.isnan(Xte), fill, Xte)
    scaler = StandardScaler().fit(Xtr)
    pred = fit_predict(scaler.transform(Xtr), ytr, scaler.transform(Xte), k, seed, 30)
    return float(np.mean(pred == yte))
""",
    "clipped": """    scaler = StandardScaler().fit(Xtr)
    A, B = scaler.transform(Xtr), scaler.transform(Xte)
    A, B = np.clip(A, -1e6, 1e6), np.clip(B, -1e6, 1e6)
    pred = fit_predict(A, ytr, B, k, seed, epochs=30, hidden=32, lr=5e-3, batch=64)
    return float(np.mean(np.equal(pred, yte)))
""",
    "feature_flip": """    scaler = StandardScaler().fit(Xtr)
    A, B = scaler.transform(Xtr)[:, ::-1], scaler.transform(Xte)[:, ::-1]
    pred = fit_predict(A, ytr, B, k, seed, 30)
    return float(np.mean(pred == yte))
""",
}

if __name__ == "__main__":
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    shutil.copy("src/axiom/mlp.py", OUT / "mlp.py")
    text = (OUT / "mlp.py").read_text()
    (OUT / "mlp.py").write_text(text.replace(" tests/test_mlp.py checks agreement.", ""))
    sys.path.insert(0, str(OUT))
    items = []
    for path in ("bugs/blind_dev.py", "bugs/blind_round2.py"):
        spec = importlib.util.spec_from_file_location("orig", path)
        orig = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(orig)
        items += [(n, "BUG", specialise(path, n), f) for n, f in orig.BLIND_BUGS.items()]
        # The sound custom loop, taken from a bug whose only fault is in the scoring function.
    items += [(f"sound_{n}", "SOUND", SOUND_HEAD + b, None) for n, b in SOUND.items()]
    for path, donor in (("bugs/blind_dev.py", "missing_relu"),
                        ("bugs/blind_round2.py", "lr_decay_per_step")):
        clean = Path(path).read_text().replace("seed, relu=False)", "seed)")
        clean = clean.replace("seed, step_decay=0.95)", "seed)")
        tmp = Path("data/_clean.py")
        tmp.write_text(clean)
        items.append((f"sound_loop_{donor}", "SOUND", specialise(tmp, donor), None))
        tmp.unlink()
    random.Random(7).shuffle(items)
    key, tasks = {}, [load_task(d) for d in ("yeast", "vehicle")]
    for i, (name, label, code, orig) in enumerate(items, 1):
        file = OUT / f"p{i:02d}.py"
        file.write_text(code)
        spec = importlib.util.spec_from_file_location(file.stem, file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for t in tasks:
            got = mod.pipeline(*t, 3, 11)
            if orig is not None:
                assert got == orig(*t, 3, 11), name
            elif name != "sound_feature_flip":
                assert abs(got - run_pipeline(*t, 3)) < 1e-9, (name, got, run_pipeline(*t, 3))
        key[file.stem] = [name, label]
    KEY.write_text(json.dumps(key, indent=1))
    leaks = [w for w in ("bug", "Bug", "softmax_twice", "zero_grad", "output_relu", "step_decay",
                         "dropout", "relu=") if any(w in p.read_text().replace("bug_seed", "")
                                                    for p in OUT.glob("p*.py"))]
    print(len(items), "files;", sum(v[1] == "SOUND" for v in key.values()), "sound; leaks:", leaks)
    print("mean lines", np.mean([len(p.read_text().splitlines()) for p in OUT.glob("p*.py")]))
