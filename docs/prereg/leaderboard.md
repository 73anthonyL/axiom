# How many leaderboard answers did a colon cut off?

STATUS: registered 2026-12-27, before any of the 6,955 models of the main part was opened. Nothing above the
line "Results" changes after that commit, except for parts that were added later and say so.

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

## Part 3: what would the scores have been? (added 2026-12-27, before it was computed)

Written after the results of part 1 below and after one of the five models of part 2, and before I looked at the other four.

**The idea.** Llama-3-70B-Instruct scored 85.4% and was cut on 5.8% of the questions. If its cut answers had been as good as its
others, it would have scored 90.7%. Abacus AI's rerun gave 90.9%. That is one model, and I had seen it when I wrote this.

**The estimate.** A Rasch model, the usual one for exams: the chance that a model gets a question right depends on the
model's ability plus the question's ease, on the log-odds scale. It is fitted on all answers of the sorted models that were not cut (a
point or no point, `unknown` left out), with a light penalty of 0.05 x² on every ability and every ease so that they stay finite.
Estimated score = the points a model has + the fitted chance of every cut answer. This assumes that an answer that was cut is as good as one that
was not, given the model and the question. That can be false, so it is tested:

1. **Against part 2.** For the finished answers of the five small models, the share that is right against the mean fitted chance. The fit never
   sees these answers.
2. **Against the rerun** of Llama-3-70B-Instruct, 90.9%. Weak, because I had seen it.
3. **On hidden answers.** 5% of the uncut answers, drawn with seed 0, are left out of a second fit. This shows only that the fit works, not that the assumption holds.

**Prediction.** Test 1: pooled over the five models, the two shares differ by less than 10 points. The median model gains 1 to 3 points,
and 5% to 15% of the models gain 5 or more.

**If test 1 fails**, the estimated scores are not published as corrections. The failure is. The one model of part 2 that I had seen: 17 of 48 right (35%).

### Which run decides test 1 (added 2026-12-28, before the last two of the five models had answered)

The 4-bit copies of part 2 decide it, as registered. Three are done (24 of 144 right). Qwen1.5-1.8B-Chat and Phi-3-mini-4k-instruct run after this
commit. The samples follow from the seed, so the fitted chances are known: 7.0 of 48 for Qwen, 32.7 of 48 for Phi-3, 69.3 of 240 for all five.

I have seen part of a second run with the original weights on another machine: stablelm-2-zephyr 15, Qwen 8, h2o-danube2 4 and gemma 1 of 48. Phi-3
is not finished there, and the files are not in this repository. If that run is completed and misses the limit of 10 points, the estimates are withdrawn, even
if the 4-bit copies stay within it.

### Correction: Phi-3 answered with other weights (added 2026-12-29, before the new run)

The leaderboard tested `Phi-3-mini-4k-instruct` on 25 April 2024. Microsoft replaced its weights on 1 July 2024, and the 4-bit copy followed on
4 July. I ran the new copy (`5b3819ed`, file 8d75680621a0), so the 30 of 48 in the results below belong to another model than the one on the leaderboard. The
weights of the other four models have not changed since their runs. I compared the files.

Phi-3 now answers the same 48 cut and 24 uncut questions again with the copy from April (`a7080099`, file eea61bcc5533). **That run replaces the old row of
test 1, whatever comes out.** The expected share does not change, because the fit never used these answers: 32.7 of 48. The other four models have 28 of 192
right. So Phi-3 needs at least 18 of 48 for test 1 to hold. With fewer, the estimates are withdrawn. The old answers stay in the repository, marked as
what they are.

The run with the original weights on a second machine may have the same mistake for Phi-3. Until that is known, its 26.7% should not be used.

### The April copy did not work, and one last run (added 2027-01-01, before the last run)

The run registered above finished on 2027-01-01 with **0 of 48** right. By the letter of my rule that replaces the old row and withdraws the estimates. I do not apply it,
because the run did not measure the model: all 72 texts consist of `<unk>`, also those of the 24 control questions, where 0 are right and the leaderboard's model had 20.

The cause is in the file. 59 of its 32,064 word rows are NaN, all of them reserved words such as `<|step|>` that no text contains. One NaN among the word scores
makes every next word `<unk>`. The July copy has no such rows, and all other numbers in the April file are valid. I found this with three everyday sentences, not with
questions of the test. `leaderboard/finish.py` now never chooses a word whose row is NaN, and changes nothing else.

**Rules for the last run,** with the same file and the same 72 questions:

- It is valid if no text contains `<unk>` and it gives the leaderboard's own verdict on at least 16 of the 24 control questions, the lowest of the five copies so far.
- If it is valid, it replaces the old row, and at least 18 of 48 are needed as before. With fewer, the estimates are withdrawn.
- If it is not valid, the estimates are withdrawn too. There is no further run.
- The failed run stays in the repository.

## Part 4: did it change the ranking? (added 2026-12-27, before it was computed)

The leaderboard ranked models by the average of six tests, and GSM8K was one of them. The final table is still public
([contents](https://huggingface.co/datasets/open-llm-leaderboard-old/contents), 7,260 rows). When I wrote this I had read only its column names and first row,
and the estimates of part 3 without four of the five models of its test 1.

**Method.** One row per model: the one whose GSM8K score is the score that I counted, within 0.01. If several fit, the first. Models marked
as flagged (contaminated) are left out, as in the leaderboard's own default view. New average = old average + the estimated gain on GSM8K / 6. Both averages are
ranked among the same models. Every cut answer is also drawn as right or wrong with its fitted chance, 200 times, for intervals.

**Main numbers:** the median change of rank, the share of models that move 100 places or more, and how many of the first 100 leave the first 100.

**Prediction.** Median change 50 to 150 places. 10 to 30 of the first 100 leave. I had seen that 40 of the first 100 *by GSM8K alone* would leave.

**Correction (2026-12-28, before any ranking was seen).** The first run matched no model at all: I had read the table's column `Flagged` backwards. In
[the website's code](https://huggingface.co/spaces/open-llm-leaderboard-old/open_llm_leaderboard/blob/main/src/leaderboard/filter_models.py) `True` means *not*
flagged, every row says `True`, and the website applied its own list of 113 models. `leaderboard/ranking.py` now leaves out that list. Nothing else changed.

**Published only if test 1 of part 3 holds.** Even then these are estimates: they say how much the ranking depended on the colon, not which model was better.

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

### Parts 2 to 4: what the cut answers were worth

Run on 2026-12-28. Two of the five registered predictions missed.

| | Predicted | Found | |
|---|---|---|---|
| Test 1: right answers against the fitted chance, five models | less than 10 points apart | 22.9% against 28.8%, **5.9 points too few** (interval 1.7 to 9.9) | held |
| Gain on GSM8K, median model | 1 to 3 points | **2.15 points** | held |
| Models that gain 5 points or more | 5% to 15% | **20.6%** (1,327 of 6,447) | **missed** |
| Median change of rank | 50 to 150 places | **28 places** (drawn: 28 to 29) | **missed** |
| Of the first 100, leave the first 100 | 10 to 30 | **20** (drawn: 17 to 24), or 13 if the estimate is as much too high as test 1 found | held |

Test 1 held, so the estimates are published: `estimates.csv`, `places.csv` and `docs/index.html`.

**Part 2.** Each model finished 48 of its cut answers. All 240 texts are in `results/leaderboard/finished/`.

| Model, as a 4-bit copy | Right | Expected | Control: right before / now, same verdict, of 24 | Original weights, second machine |
|---|---|---|---|---|
| `Phi-3-mini-4k-instruct`, weights of April 2024 | 27 of 48 | 32.7 | 20 / 20, 20 | not usable |
| `stablelm-2-zephyr-1_6b` | 17 of 48 | 17.1 | 9 / 10, 19 | 15 |
| `h2o-danube2-1.8b-chat` | 7 of 48 | 11.2 | 9 / 7, 20 | 4 |
| `Qwen1.5-1.8B-Chat` | 4 of 48 | 7.0 | 6 / 9, 19 | 8 |
| `gemma-2b-it` | 0 of 48 | 1.3 | 4 / 0, 20 | 1 |
| **All five** | **55 of 240** | **69.3** | **48 / 46, 98 of 120** | |

- **Corrected on 2027-01-01.** The first version of this table had 30 of 48 for Phi-3, from weights that Microsoft published after the leaderboard's run. With the right weights it is 27.
  A run in between failed for a technical reason, described above. Both are kept in `results/leaderboard/not_counted/`. In one of the 72 new answers the model drifts into program code.
  It counts as wrong.
- **The estimates are too high for these models.** The interval leaves out zero. If every cut answer is worth 0.80 of its estimate, as found here, the median gain is 1.7 points, the median
  change of place 22, and 13 of the first 100 leave. At the low end of the interval, 0.66, it is 11 (`lower.json`, not registered).
- **The second machine.** With the original weights the other four models had 15, 4, 8 and 1 right, 28 of 192, the same total as here. Its 36 for Phi-3 may come from the later weights, so
  the 26.7% that I published for that run is withdrawn. Its files are not in this repository.
- **Small models only.** The best of the five scores 74.5%. For a large one there is one check, which I had seen before: `Meta-Llama-3-70B-Instruct` scored 85.4%, the
  estimate is 90.6% and Abacus AI's rerun gave 90.9%.
- **Test 3.** On 391,471 hidden answers the fit expects 38.48% right and 38.49% were right (AUC 0.937). It works on answers that were not cut.

**Part 4.** 6,389 models have a row in the final table with the score that I counted and are not flagged. 13.9% of them move 100 places or more.

- **The top barely changed.** Nine of the first ten stay in the first ten, and the first four keep their places. GSM8K is one of six tests, and the good models lost similar shares: 3.8% to 7.2% for the middle
  80 of the first 100, against 1.7% to 18.6% for the middle 80% of all.
- **Single models moved a lot.** `Yi-34B-Chat` goes from 31.9% to an estimated 52.7% on GSM8K, and from place 2,421 to 1,870.
- **The longest jumps are the least certain.** `Walter-Mistral-7B` gains 80 points, and that rests on the one answer that was not cut.
- The leaderboard's default view also hid merged and deleted models. They are included here.
- The drawn intervals contain only the luck of single answers, not the error that test 1 found.

### Part 1 again, on a second machine

Repeated from the public sources: 7,052 of 7,054 models have exactly the same row as `models.csv`. The other two, `namanpundir/theus_concepttagger` and
`L-R/LLmRa-2.7B`, differ only in how many answers are `none` and how many `unknown`, because that machine had another copy of the OPT tokenizer. The
published table was not changed, and the second one is not in this repository.
