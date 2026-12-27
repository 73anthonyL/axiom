# axiom

When a machine-learning reproduction misses its target, was it a bug, an unlucky seed, or a claim
that was never true? This project plants known causes, then measures how often they can be
identified and how few extra runs it takes.

Status: early, and the main idea did not hold up. The registered first test
(`docs/prereg/day1_kill_test.md`) was inconclusive, and in later exploratory tests an LLM reading the
code found more bugs than any method that runs it. Results and limits: `docs/DAY1_RESULTS.md`.

```bash
uv sync
uv run python -m axiom.cases --out data/day1.jsonl --master 20261226 --per-cell 10
uv run python -m axiom.evaluate --cases data/day1.jsonl --out results/day1
uv run pytest
```
