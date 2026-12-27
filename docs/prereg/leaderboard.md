# How many leaderboard answers did a colon cut off?

STATUS: registered 2026-12-27, before any of the 6,955 models of the main part was opened. Nothing above the
line "Results" changes after that commit.

## Question

From late 2023 to June 2024 Hugging Face's Open LLM Leaderboard (version 1) ranked models partly by GSM8K, 1,319
school maths questions. Its task stopped a model at the first ":", "Question:" or "Question". A model that
wrote "First we find the total:" was stopped there and got no point.

**This is a known mistake.** Users reported it ([#674](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard/discussions/674),
[#770](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard/discussions/770)), and Hugging Face wrote
that it "unfairly pushed down the performance of many verbose models" and that rerunning more than 6,000 models
was too expensive. I found no count of how many models it hit, or how hard. That count is the question here.

## Method

The leaderboard published every answer of 7,055 models. The stored text ends before the ":", but the stored tokens
still contain it. `leaderboard/regrade.py` turns the tokens back into text with the public tokenizer family that
best reproduces the stored answers, and reads what came next. No model is run.

Each answer gets one label:

| Label | Meaning |
|---|---|
| right | a point on the leaderboard |
| refused | the right number after `####`, but written as `$5`, `5.` or `5.00` |
| wrong | another number after `####` |
| **cut** | stopped by ":" before any `####` |
| seen | the same, and the last number before the cut is the right one |
| long | stopped by the limit of 256 tokens |
| none | ended by itself or began a new question, without `####` |
| unknown | the tokens do not reproduce the stored text |

A ":" after a label of a new turn at the start of a line ("User:", "### Instruction:", "Q:") counts as `none`.

**Main numbers**, over the models with a complete GSM8K run and a fitting tokenizer, one run (the last) per model:

1. the share of questions that were cut (`cut` + `seen`), median over models;
2. the share of models that lost their answer on more than 10% of the questions.

**What this cannot show:** whether a cut answer would have been right. The official score is the lower limit and the
official score plus the cut share is the upper limit. Part 2 is about the truth in between.

## What I had seen before writing this

100 random models (seed 0), used to build the script. 93 could be sorted: median 6.3% cut, 21 of 93 above 10%. These 100
stay out of the main numbers. My copy of the grader gave the leaderboard's own verdict on every one of their answers.

## Prediction

Median between 5% and 8%. Between 18% and 30% of the models above 10%. At least 90% of the models with a GSM8K
run can be sorted.

## Part 2: would the cut answers have been right?

For small models that run on a laptop: give the model the same prompt and its own text up to the ":", let it go on without
that stop, and grade the finished answer with the leaderboard's own pattern. The models are chosen before looking at
their share of right answers. A second check needs no run: Abacus AI reran two large models without the ":" and reported
85.8% to 90.9% and 67.8% to 88.9% (#770). Their cut shares from part 1 should be at least as large as those gains.

### The five models of part 2 (added 2026-12-27, while part 1 was running and before any of its results were read)

`Phi-3-mini-4k-instruct`, `Qwen1.5-1.8B-Chat`, `stablelm-2-zephyr-1_6b`, `h2o-danube2-1.8b-chat` and `gemma-2b-it`: known chat
models on the leaderboard that fit into 8 GB of memory, mostly as 4-bit copies. Up to 48 cut answers each, drawn with seed 0. As a control,
24 uncut questions each are answered from the start: a 4-bit copy is not the leaderboard's model, and this shows how much that matters.

Small models get few questions right, so their share says little about large ones. For those only the reruns by Abacus AI exist.

## Results

Run once on 2026-12-27 after the tag `leaderboard-frozen`, about 35 minutes on a laptop, without running a model. Every row: `results/leaderboard/models.csv`.

| | Predicted | Found |
|---|---|---|
| Share of questions cut, median over models | 5% to 8% | **6.4%** (95% interval 6.2 to 6.5) |
| Models cut on more than 10% of the questions | 18% to 30% | **27.5%** (1,772 of 6,447; interval 26.4 to 28.6) |
| Models with a GSM8K run that could be sorted | at least 90% | 95.6% (6,447 of 6,747) |

8,503,593 answers were sorted, and my copy of the grader gave the leaderboard's own verdict on every one. 784,446 answers
were cut. Of the 6,955 models, 207 have no GSM8K run, 300 use a tokenizer I did not have, and the files of one are missing.

- **Good models were hit as well.** Among the best tenth by score the median is 5.6%.
- **Some well-known chat models were hit hard:** `Yi-34B-Chat` scored 31.9% and was cut on 46.3% of the questions,
  `zephyr-7b-beta` scored 27.1% and was cut on 30.4%. `Meta-Llama-3-70B-Instruct` scored 85.4% and was cut on 5.8%.
- **The answer key has the same problem.** 119 of the 1,319 reference solutions (9.0%) contain a ":" before `####`, so a
  model that wrote them word for word would have been cut there too.

### Right answers refused for the way they were written

This part needs no guess: the model gave the right number after `####`, and the pattern did not accept it. It asks for
exactly one space and digits, and it keeps a full stop at the end. 18,875 answers in 3,731 models. 246 models lost at least one point:

| Model | Score | With these answers | What it wrote |
|---|---|---|---|
| `liuchanghf/phi2-mmlu-lora` | 1.0% | 53.3% | `####5` |
| `wassemgtk/16b-experiment-llama-2` | 0.8% | 32.4% | `####5` |
| `CalderaAI/30B-Epsilon` | 24.6% | 33.3% | `#### 90.` |
| `152334H/miqu-1-70b-sf` | 67.7% | 72.2% | `#### $125` |

I found this table after the main numbers. It was not registered as a main number, only the label was.

