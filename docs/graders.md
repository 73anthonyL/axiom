# axiom-graders: does the benchmark grade right answers as right?

When a model scores lower than its paper says, the benchmark's own grader can be the reason.
`axiom-graders` tests graders the way a teacher would test an answer key: it hands in replies whose
grade is already known. It uses no language model, needs no GPU and downloads about 100 questions per task.

```bash
git clone https://github.com/EleutherAI/lm-evaluation-harness
uvx --from "axiom @ git+https://github.com/73anthonyL/axiom" --with lm-eval \
    axiom-graders --source lm-evaluation-harness copa gsm8k metabench
```

```
copa: 100 questions, 2 complaints
  ? loose space: too much white space before the answers of the examples, 17 of 17
      'The children knocked over a lamp because' '  ' ' they had a pillow fight.'
  ! two spaces: two spaces stand between the question and every answer, 100 of 100
      'The man turned on the faucet therefore' + '  the toilet filled with water.'
gsm8k: 100 questions, fine
metabench: 100 questions, 1 complaint
  ! left out: members without the averaged mark do not count in the group's score, 1 of 6 [metabench]
      metabench_gsm8k
```

`!` is a firm complaint and `?` a remark. Read the code before you report either: a benchmark can be strict
on purpose, and the tool can be wrong (see "How good is it").
`--framework` picks `lm-eval` (default), `lighteval` or `inspect`.

## As a check of pull requests

A repository with benchmark tasks can test every task that a pull request changes. A firm complaint fails the
check and is shown next to the changed file. It needs no key and no model.

```yaml
name: graders
on: pull_request
permissions:
  contents: read
jobs:
  graders:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with: {fetch-depth: 0}
      - uses: 73anthonyL/axiom@v0.5.1
        with: {framework: lm-eval}
```

On your own machine: `axiom-graders --source . --changed origin/main --strict`. A changed `utils.py` or template counts
for all tasks in its folder. If more than 20 tasks changed, 20 of them are tested, evenly spread (`--most`).

## What it hands in

| Reply | A sound grader |
|---|---|
| The right answer, in 16 common ways to write it, such as `The answer is 18.` and `\boxed{18}` | gives full marks for at least one of them, and for all questions |
| The right answer with a space, a line break, bold, capitals or a comma in 1,000 | does not change its mind |
| The right answer after reasoning that names other answers | still gives full marks |
| The answer to another question, a wrong number that contains the right one, nothing, "I don't know.", every option at once | gives no marks |
| The right answer, followed by the next question, as base models do | reads the first answer |
| For multiple choice: the right option, a wrong one, always the same one, and very unlikely ones | tells them apart |

It also reads the prompts: raw template code, a missing right option, the same option twice, examples
without answers or written differently from the question, the question itself among the examples, two
spaces before the answer, a stop string inside the right answer or inside an example, step-by-step reasoning that
ends at the first line break, a length limit shorter than the worked solutions. For groups of lm-evaluation-harness tasks it checks that the average uses a mark that
the members have.

## How it runs the benchmark's code

The harness's own code builds the prompts and grades the replies, so what is tested is what runs. That
code is downloaded, so it runs in axiom's sandbox without network.

The rows are downloaded outside the sandbox, as data. They come from the Parquet copy that Hugging Face keeps of
most public datasets: the end of such a file says where each block of rows lies, so the first and last 50 rows of
a file of any size cost a few range requests. The hub states its limits in every answer, and the tool waits when
few requests are left. Datasets without a Parquet copy, with pictures or with dates come from the slower rows
server, one request per second.

For 30 random dataset parts (47 splits) this takes 11 seconds. The rows server alone needs 81 requests, so at least
81 seconds, and took 210. On all 768 splits that I could compare, both ways gave the same rows. Another 47 had to come from
the rows server ([results/rows](../results/rows/speed.json)).

## How good is it

**On bugs that maintainers fixed.** The rules, a prediction and the frozen code were pushed to GitHub before any
result was known. The test: 35 merged fixes of lm-evaluation-harness that were kept closed while the tool was
built, each run just before and just after the fix. Of the 23 that could be tested, the tool clearly caught **6 (26%, 95% interval 13% to 46%)**, and
hinted at 3 more. It is a cheap first look, not a replacement for a careful reader. Every case, the misses
and the other half: [prereg/graders.md](prereg/graders.md).

**On groups.** Run on all 860 groups of the harness on 27 December 2026 (commit 65a25f43), the group check
raised 33 complaints. 30 of them name mistakes that other people had reported in issues or pull requests
that were still open, for example that the AfroBench groups average `acc` while their tasks report `bleu` and
`chrf` ([#4480](https://github.com/EleutherAI/lm-evaluation-harness/issues/4480)). One was false, and the tool
now marks that kind with `?`. I learned this check from two older fixes, not from these reports.

**False alarms.** I drew random tasks and judged every firm complaint (`!`) from the code and the data. In the
first 28 tasks that could be tested, 12 got one: 4 were real problems, 3 were strict on purpose and 5 were
mistakes of the tool. After fixing those, 7 of 27 new tasks got one: 3 real, 4 mistakes. So **15% of
the new tasks (95% interval 6% to 32%) got a firm complaint that is not a bug**. Expect to check about two
complaints for every real problem. The causes of the last four are fixed too, but that is not measured yet.

## Right answers that get cut off

The maintainers of lm-evaluation-harness have asked since December 2023 for a check of all tasks for stop
strings that cut valid answers off ([#1086](https://github.com/EleutherAI/lm-evaluation-harness/issues/1086)).
The tool found such a task by itself, so I ran that check over every task in which the model writes text (commit
65a25f43): one task for each distinct design, about 100 questions each. 252 of 346 designs
could be read. The others need gated data, files outside the Hugging Face rows, or missing packages. Then I counted
the hits on the whole split, graded by the harness itself:

| Task | Stops | Questions that a perfect reply loses |
|---|---|---|
| `drop` | `.` | 1,382 of 9,536 (14.5%), known since 2023 ([blog post](https://huggingface.co/blog/open-llm-leaderboard-drop)) |
| `nq_open` | line break, `.` and `,` | **310 of 3,610 (8.6%)**, such as "R. H. Thomson" |
| `norsummarize_instruct` | line break | 10 of 197 (5.1%), lists with several lines |
| `norrewrite_instruct` | line break | 2 of 144 (1.4%) |
| `triviaqa` | line break, `.` and `,` | 45 of 17,944 (0.3%) |

The stops of `nq_open` come from the LLaMA paper, which ends an answer at "the first line break, final dot or
comma". Just removing them is no repair. Qwen2.5-0.5B-Instruct answered 400 random questions with five examples: 20
right with the stops, 16 without them, because it often writes on after the answer. Counting a reply if the whole
line or its part before the first dot or comma is right gave 22, and no reply lost its point.

```bash
python graders/stops.py designs lm-evaluation-harness rows designs.json
python graders/stops.py full lm-evaluation-harness rows full.json drop:answers nq_open triviaqa
```

This says nothing about reasoning that is cut before the answer, and another language or subject of the same design
can differ from the one that was read. Results: [results/stops](../results/stops).

## What it cannot see

- Wrong answers in the data. If the key says 7 and the truth is 8, handing in 7 gets full marks. Other work finds
  those from the answers of many models: [Land and Bikel](https://arxiv.org/abs/2605.30504) and
  [Fantastic Bugs](https://arxiv.org/abs/2511.16842).
- Tasks that need another model as the judge, a container, or a dataset without public rows.
- Whether a complaint matters. A strict grader can be what the benchmark's authors wanted.
- Mistakes that show in fewer than about 1 in 100 questions.

## Earlier work

Handing a grader answers with a known grade is an old idea, and several projects do it for
benchmarks: [knownbad](https://github.com/devjoinedthechat/knownbad) and evalmut test graders with
right, wrong and empty answers, Harbor runs an oracle and a do-nothing agent on every task, and the
guides of inspect_evals ask authors for a solver that always answers correctly.
[Auto Benchmark Audit](https://arxiv.org/abs/2605.26079) sends an LLM agent over 168 benchmarks, and
[lm-evaluation-harness #4007](https://github.com/EleutherAI/lm-evaluation-harness/issues/4007) counts
risky settings in 4,524 tasks without running them. What this tool adds is the combination: known
answers, prompt checks and group checks in one run, on the harness's own code, over many tasks.
