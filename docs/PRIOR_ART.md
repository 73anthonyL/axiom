# Prior art

Checked 2026-12-26 by web search and arXiv abstracts. RECLAIM and VERITAS were read in part; the
rest from abstracts only. Several items are unreviewed preprints. No direct match was found, which
is weak evidence of novelty, not proof.

## What is already done, so we must not claim it

| Area | Work | What it covers |
|---|---|---|
| Reproducing papers with agents | RECLAIM (2609.28850), VERITAS (2607.02931), ReproBoundary (2612.03381) | Running the paper and judging the claim |
| Choosing tests by value of information | Heckerman et al., decision-theoretic troubleshooting (1990s); Chen et al. (1703.05452) | The selection method we use. Not our invention |
| Diagnosing faulty training programs | DeepFD (2205.01938), AutoTrainer, DeepLocalize | Fault type from signals recorded *during* training |
| Injecting bugs into ML repositories | BuggyMLE (2611.25088): 6,600 variants | Whether agents can *repair* the code |
| Choosing experiments with LLMs | 2611.29467 (kinetics), 2610.20832 (trained policies) | Planning quality in other domains |
| Attributing reproduction gaps | 2604.21965 (social science) | An LLM step traces discrepancies to causes |

`ShahVandit/silent-ml` appeared in search as an environment for silent training failures. The
repository could not be opened, so its overlap is unknown.

## What looks open

RECLAIM reports 76 runs that executed a faithful pipeline and still missed, and says it cannot
separate agent error from seed and hardware variance. The combination we have not found:

1. "Unlucky seed" and "the claim was wrong" sit beside bugs as competing explanations.
2. The true cause is known, so diagnoses and their stated confidence can be scored.
3. Every extra run is counted, so accuracy is reported per unit of compute.

## How this could still fail as a contribution

- A reviewer may call it fault diagnosis with two extra labels. The answer has to be a result that
  bug-only tools cannot produce, such as a measured rate of calling true claims false.
- Planted faults may not resemble real ones. Only a test on published results speaks to that.
