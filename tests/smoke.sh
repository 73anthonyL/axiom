#!/usr/bin/env bash
# Install a built package as a user would, and diagnose one broken pipeline with it.
set -euo pipefail
wheel=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
dir=$(mktemp -d)
export UV_TOOL_DIR=$dir/tools UV_TOOL_BIN_DIR=$dir/bin
uv tool install -q --python 3.12 "axiom[api] @ file://$wheel"
cd "$dir"
mkdir code
cat > code/pipeline.py <<'PY'
from sklearn.neighbors import KNeighborsClassifier


def pipeline(Xtr, ytr, Xte, yte, seed):
    return float(KNeighborsClassifier(5).fit(Xtr[:20], ytr[:20]).score(Xte, yte))
PY
tools/axiom/bin/python - <<'PY'
import json

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

rng = np.random.default_rng(0)
X = rng.normal(size=(900, 4))
y = (X[:, 0] + X[:, 1] ** 2 > 0.5).astype(int)
split = dict(Xtr=X[:600], ytr=y[:600], Xte=X[600:], yte=y[600:])
np.savez("data.npz", **split)
right = KNeighborsClassifier(5).fit(split["Xtr"], split["ytr"]).score(split["Xte"], split["yte"])
open("claim", "w").write(str(right))
fix = {"file": "pipeline.py", "old": "Xtr[:20], ytr[:20]", "new": "Xtr, ytr", "why": "all rows"}
json.dump({"mistakes": [fix]}, open("reading.json", "w"))
PY
bin/axiom --code code --data data.npz --claim "$(cat claim)" --reading reading.json | tee said.txt
grep -q "verdict          BUG" said.txt
tools/axiom/bin/python -c "import anthropic, axiom.reader; assert 'PAPER.md' in axiom.reader.instructions()"
echo "installed package works"
