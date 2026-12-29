# The tests of axiom, one by one

The short version is in the [README](../README.md). Every test was registered in advance and graded once, and
`bash tests/regrade.sh` recomputes the grades from the saved verdicts.

## First test: mistakes planted by LLM agents

The rules, a prediction and fingerprints of the sealed test material were committed before the test
was opened. Five LLM agents wrote it (12 codebases, 24 mistakes, eight kinds of data damage), and
four others read the code. 285 cases, graded once.

| Method | Balanced accuracy | True claims called false |
|---|---|---|
| **axiom** | **93.6%** | **6.4%** |
| Believe the reader, test nothing | 84.5% | 22.7% |
| Trained classifier on 16 runs | 77.6% | 14.2% |
| Rerun 8 times and compare | 65.7% | 68.1% |

Balanced accuracy counts setup problems, luck and false claims equally, so always blaming the setup
would score 33.3%. axiom beats the trained classifier by 15.9 points (95% interval 6.9 to 25.5). On Linux
the classifier comes out 1.1 points stronger, so there the lead is 14.8 (6.1 to 24.2). Counted plainly,
axiom named the exact cause in 259 of all 285 cases (90.9%). Registration, every number and the failures:
[docs/prereg/final_exam.md](prereg/final_exam.md).

## Second test: mistakes that people made

The same tool, unchanged, on 26 mistakes that people made by accident and later fixed in eight
open-source projects such as imbalanced-learn and mlxtend. 255 cases, registered in advance, graded once:
**97.4% against 78.4%** for the trained classifier (+19.1, interval 12.6 to 26.0; +18.6 on Linux). The readers found all 26
mistakes and raised no false alarm on the 26 fixed programs.

**This probably flatters it.** The readers recognised every project they were asked about, and for 21 of
the 26 mistakes they said they remembered the bug, its fix or the right code. So the test cannot separate
finding a mistake from remembering it: [docs/prereg/human_mistakes.md](prereg/human_mistakes.md).

## Third test: mistakes too new to remember

So the same tool was tested again on 23 mistakes from nine projects such as aeon, fairlearn and pyod, all
fixed between 2026-11-11 and 2026-12-25. The readers' knowledge ends in October 2026. 216 cases,
registered in advance, graded once: **97.9% against 76.2%** (+21.8, interval 14.0 to 29.4; +20.2 on Linux). The readers found
21 of the 23 mistakes and raised no false alarm on the 23 fixed programs. axiom called 2 of 78 true claims
false, the trained classifier 15.

The readers did most of the work. Their word alone scores the same 97.9%. Running the repairs made the
difference when the code was broken *and* the claim was false: 69 of 69 right, against 6 of 69. Both missed
mistakes, and what else this does not show:
[docs/prereg/fresh_mistakes.md](prereg/fresh_mistakes.md).

## Stress test: short papers

The papers above state nearly every step, and real ones do not. So the third test was repeated with each
paper cut to 70 to 100 words and with new readers, also registered in advance. They found 20 of the 23
mistakes. axiom scored **95.0% against 76.2%** (+18.9, interval 11.6 to 26.4; +17.3 on Linux). On this
score the reader's bug reports alone do as well (94.9%). They fail when the code is broken *and* the claim
is false: 9 of 69 right, against 60 of 69 for axiom. The cost of a short paper is that axiom excuses more
false claims, because more settings are open: [docs/prereg/short_papers.md](prereg/short_papers.md).

## Does it need a large model?

The same short papers, read by smaller Claude models. This score weighs four kinds of case equally, including
broken code with a false claim. "Alone" believes the bugs that the model reports.

| Reader | Cost per program | Alone | With axiom's checks |
|---|---|---|---|
| Haiku 5.5 | $0.012 | 70.4% | **90.4%** |
| Sonnet 5.6 | $0.058 | 75.4% | **95.4%** |
| Opus 5.6 | $0.179 | 74.4% | **93.0%** |

Registered in advance: the cheapest model with checks beats the most expensive one alone (+16.0, interval 9.5 to
22.5). **That advantage comes from the cases where code and claim are both wrong.** Without them Haiku with checks
is behind Opus alone (89.2% against 94.9%, a difference within the noise), and it calls more true claims false, 10 of 78
against 4: [docs/prereg/small_readers.md](prereg/small_readers.md).
