# Blind bugs

Each file defines `BLIND_BUGS`, a dict of broken pipelines written by someone who had not seen the
diagnostic tool. Once a file has been used to improve the tool it is development data, not a test.

| File | Author | Used for |
|---|---|---|
| `blind_dev.py` | LLM agent, shown only `pipeline.py` and `mlp.py` | Blind round 1, then development |
| `blind_round2.py` | A second LLM agent, same rules | Blind round 2 |

## Writing a new set

Do not read `src/axiom/probes.py`, `docs/` or `results/` first. Read only `src/axiom/pipeline.py`
and `src/axiom/mlp.py`, then copy `template.py`. Good bugs are ones you have actually made or seen.

- Same signature: `(Xtr, ytr, Xte, yte, seed, bug_seed) -> score`.
- Silent: it runs, and the score is believable.
- The same bug on every rerun: its own randomness comes from `bug_seed`, never `seed`.
- One mistake per function.
