# axiom

You rerun a paper's experiment and get a lower number. Is it your code, your data, something the
paper forgot to say, bad luck, or is the paper wrong?

axiom answers in that order, and only accuses the paper when nothing else explains the gap.

The benchmark's own grader can be wrong too. `axiom-graders`, a command and a
[GitHub Action](docs/graders.md#as-a-check-of-pull-requests), tests graders without a language model. It found that
[8.6% of the questions of NQ-Open](#is-the-benchmarks-grader-right) can never be marked right in lm-evaluation-harness.
And [8.5 million saved answers](#how-much-damage-can-one-grading-bug-do) show what one such bug did to a public leaderboard:
an estimated 20 of its first 100 models would not have been there.

| Step | What happens | Verdict if it explains the miss |
|---|---|---|
| Read | An LLM compares the code with the paper and proposes exact repairs | none yet |
| Repair | Each repair is run. It counts only if it restores the claimed score | `BUG` |
| Audit | The two data files are compared without running the pipeline | `DATA` |
| Rerun | Eight seeds: does the claim fit the spread? | `LUCK` |
| Try | Reasonable values of any setting the paper left out | `UNSTATED` |
| | Nothing checked explains the miss. That is not proof that the number is false | `CLAIM` |

## Result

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
[docs/prereg/final_exam.md](docs/prereg/final_exam.md).

### Second test: mistakes that people made

The same tool, unchanged, on 26 mistakes that people made by accident and later fixed in eight
open-source projects such as imbalanced-learn and mlxtend. 255 cases, registered in advance, graded once:
**97.4% against 78.4%** for the trained classifier (+19.1, interval 12.6 to 26.0; +18.6 on Linux). The readers found all 26
mistakes and raised no false alarm on the 26 fixed programs.

**This probably flatters it.** The readers recognised every project they were asked about, and for 21 of
the 26 mistakes they said they remembered the bug, its fix or the right code. So the test cannot separate
finding a mistake from remembering it: [docs/prereg/human_mistakes.md](docs/prereg/human_mistakes.md).

### Third test: mistakes too new to remember

So the same tool was tested again on 23 mistakes from nine projects such as aeon, fairlearn and pyod, all
fixed between 2026-11-11 and 2026-12-25. The readers' knowledge ends in October 2026. 216 cases,
registered in advance, graded once: **97.9% against 76.2%** (+21.8, interval 14.0 to 29.4; +20.2 on Linux). The readers found
21 of the 23 mistakes and raised no false alarm on the 23 fixed programs. axiom called 2 of 78 true claims
false, the trained classifier 15.

The readers did most of the work. Their word alone scores the same 97.9%. Running the repairs made the
difference when the code was broken *and* the claim was false: 69 of 69 right, against 6 of 69. Both missed
mistakes, and what else this does not show:
[docs/prereg/fresh_mistakes.md](docs/prereg/fresh_mistakes.md).

### Stress test: short papers

The papers above state nearly every step, and real ones do not. So the third test was repeated with each
paper cut to 70 to 100 words and with new readers, also registered in advance. They found 20 of the 23
mistakes. axiom scored **95.0% against 76.2%** (+18.9, interval 11.6 to 26.4; +17.3 on Linux). On this
score the reader's bug reports alone do as well (94.9%). They fail when the code is broken *and* the claim
is false: 9 of 69 right, against 60 of 69 for axiom. The cost of a short paper is that axiom excuses more
false claims, because more settings are open: [docs/prereg/short_papers.md](docs/prereg/short_papers.md).

### Does it need a large model?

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
against 4: [docs/prereg/small_readers.md](docs/prereg/small_readers.md).

## Try it

```bash
uv sync
uv run python examples/demo.py                   # broken code, honest paper
uv run python examples/demo.py --inflate 0.08    # broken code, inflated paper
```

```
paper says         0.700
code as found      0.519  (8 runs)
reader's finding   training.py: ... the schedule is built in epochs and called with a step count ...
code repaired      0.703  (8 runs)
data audit         nothing wrong
verdict            BUG
```

### On your own code

```bash
uv tool install "axiom[api] @ git+https://github.com/73anthonyL/axiom"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
axiom --code FOLDER --data split.npz --claim 0.90 --claim-sd 0.004 --claim-seeds 5 --paper method.md
```

`FOLDER/pipeline.py` must define `pipeline(Xtr, ytr, Xte, yte, seed) -> score`, and `method.md` is the
paper's method section. One command then does everything: a model reads the code and proposes repairs,
every repair is run, the data is checked, and the verdict is printed with the evidence.

- **Models.** `--model` picks the Claude model. `--reader claude-code` uses the `claude` program instead of
  the API, and `--reading answer.json` uses a saved answer and no model. Text in a paper or in code cannot
  make the model act, because it is given no tools.
- **Sandbox.** The code and the repairs run without network, without your environment variables and without
  access to your home folder, and can write only to a temporary folder. This uses `sandbox-exec` on macOS and
  bubblewrap on Linux (`apt install bubblewrap`); without one of them axiom refuses to start. It does not limit
  memory or disk use, and it is not a virtual machine.
- **Same quality as the tests.** There the readers were agents that opened the files themselves. Here the
  model gets everything in one message. On the 216 short-paper cases that works as well, 93.2% against 93.0% on
  the four-kind score above, for half the price, $0.09 per program: [docs/prereg/built_in_reader.md](docs/prereg/built_in_reader.md).
- **Not told your library versions.** So it can call a new argument a mistake. Running the repair usually
  catches that.

## Is the benchmark's grader right?

A score can also miss because the benchmark grades it wrongly. `axiom-graders` tests graders like an answer
key: it hands in replies whose grade is already known, reads the prompts, and needs no language model.

```bash
axiom-graders --source lm-evaluation-harness copa gsm8k metabench
```

```
copa: 100 questions, 2 complaints
  ...
  ! two spaces: two spaces stand between the question and every answer, 100 of 100
      'The man turned on the faucet therefore' + '  the toilet filled with water.'
gsm8k: 100 questions, fine
metabench: 100 questions, 1 complaint
  ! left out: members without the averaged mark do not count in the group's score, 1 of 6
```

It reads lm-evaluation-harness, lighteval and inspect_evals. On 35 real bugs that maintainers had fixed, kept
closed until the code was frozen, it clearly caught **6 of the 23 it could test** (26%, interval 13% to 46%). So
it is a cheap first look, not proof that a benchmark is fine.

What it found by itself: **310 of the 3,610 questions of NQ-Open (8.6%) cannot be answered** in
lm-evaluation-harness, because the harness stops reading at the first dot or comma and the right answer is
"R. H. Thomson". A run over 252 different task designs found right answers cut off in three more tasks
([table](docs/graders.md#right-answers-that-get-cut-off)). It also finds a bug this project
reported, two lighteval tasks where answering "A" every time scores 100% and 98.6%
([#1636](https://github.com/huggingface/lighteval/issues/1636)), though an LLM reading the code found that first.

It is also a GitHub Action, which tests only the tasks that a pull request changes and marks the complaint on the
changed file: `uses: 73anthonyL/axiom@v0.5.1` ([setup](docs/graders.md#as-a-check-of-pull-requests)).

How it works, what it misses and earlier work: [docs/graders.md](docs/graders.md).

## How much damage can one grading bug do?

Hugging Face's first Open LLM Leaderboard stopped a model at the first ":" in its maths test, GSM8K. "First we find
the total:" ended the answer, with no point. Hugging Face named the problem and said that rerunning more than 6,000
models was too expensive. I found no count of the damage, so I made one, without running a model: the leaderboard
published the tokens of every answer, and the ":" is still in them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/leaderboard/cut-dark.svg">
  <img src="results/leaderboard/cut-light.svg" alt="Histogram of 6,447 models by the share of maths answers cut off at a colon. 1,772 models, 27.5%, were cut on more than 10% of the questions.">
</picture>

| 8.5 million answers of 6,447 models | |
|---|---|
| Answers cut off by the ":", typical model | **6.4%** |
| Answers where my copy of the grader gives the leaderboard's verdict | 100% |
| Models that lost at least one point because a right answer was written as `####5` or `#### $5` | 246 |

One of those went from 53.3% to 1.0% for a missing space.

**What were the cut answers worth?** A cut answer is a lost chance, not always a lost point. A Rasch model, the usual one for exams, was
fitted on the answers that were not cut and gives every cut answer its chance of being right.

| Estimate | |
|---|---|
| Points lost on GSM8K, typical model | **2.15** |
| Models that lost 5 points or more | 20.6% |
| Change of place on the whole leaderboard, typical model | 28 of 6,389 |
| Models of the first 100 that leave the first 100 | **20** (17 to 24) |

To test it, five small models finished 240 of their cut answers. The estimate expected 28.8% to be right. It was 24.2% with 4-bit copies on a laptop
and 26.7% with the original weights on a second machine, so the estimate may be a little too high. The registered limit was 10 points. Two of my five predictions missed: I expected fewer models to lose 5 points, and larger
changes of place. Rules, predictions and results: [docs/prereg/leaderboard.md](docs/prereg/leaderboard.md).

**[Look up a model](https://73anthonyl.github.io/axiom/)**

## What it cannot do

- **See damage that both data files share.** That caused 8 of its 9 false accusations. It also caused
  the one large miss I found in 150 real published scores: scikit-learn's loader kept a column that
  the dataset's own record says to drop, and the published score was right
  ([docs/REAL_CASES.md](docs/REAL_CASES.md)). Before believing `CLAIM`, compare your files with the source.
- **Tell a false claim from a vague paper.** If a setting is missing and some value of it reaches the
  number, the paper gets the benefit of the doubt.
- **Show that it works on real papers or on large models.** All programs in the tests are short and run on
  small tables, and LLMs wrote their papers from the fixed code. The short ones are cut from the long
  ones, and real papers can also be vague or wrong.

## What failed first

The original idea was to pick the most informative rerun at each step. Its registered test was
inconclusive (+2.4 points, interval -1.6 to +6.3), and reading the code beat it. That is why reading
comes first here: [docs/DAY1_RESULTS.md](docs/DAY1_RESULTS.md).

## Check the grading

```bash
uv run pytest
bash tests/regrade.sh   # recompute all seven published grades from the saved verdicts, about a minute
```

GitHub runs both on Linux and macOS for every change.

`src/axiom/triage.py` is the method. `reader.py` asks the model, `sandbox.py` runs the code and `audit.py`
checks the data. `exam.py`, `rivals.py` and `grade.py` are the test. `bugs/rounds/F` is the opened test
material, `bugs/kit` the briefs its authors were given.
`bugs/human`, `bugs/rounds/H` and `bugs/rounds/N` are the same for the second and third tests, with the
source of every mistake and the licences of the projects.
Prior work: [docs/PRIOR_ART.md](docs/PRIOR_ART.md).

## License

[MIT](LICENSE). It does not cover the code from other projects in `bugs/rounds/H` and `bugs/rounds/N`, which keeps the licences in
`bugs/human/licenses`.
