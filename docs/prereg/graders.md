# Exam for `axiom-graders`, written before any result

**Question.** How many real scoring bugs of lm-evaluation-harness does `axiom-graders` find by itself,
without a language model, and how often does it complain about nothing?

**Cases.** Bugs that the maintainers fixed themselves. All merged pull requests from number 2900 on
whose title or text matches `fix|bug|wrong|incorrect|broken|invert|mismatch` and which change a task,
a filter, a metric or the task classes. A separate reader, who was not told what the tool checks,
labels each one from its diff: *score* (answers were graded wrongly), *prompt* (the model saw a wrong
prompt, choices, stop string or length limit), *load* (could not run) or *other*. Only *score* and
*prompt* cases are in the exam.

**Split.** Even pull request numbers are for building the tool. Odd numbers are held out: nobody
looks at them, and the tool does not run on them, until its code is frozen in a commit. After that
the held-out half runs once. Changes made later do not count.

What I had seen before the split: a list of about 38 titles of recent scoring fixes, and the bugs of
our own hunt on the current code. None of the hunt's bugs is an exam case.

**Run.** For each case, every named task (up to five) runs on the code just before the fix and just
after it, with the same downloaded rows, at most 100 questions.

**Counts.**
- *Caught*: a named task gets a complaint before the fix that is gone after it (same check and same
  metric). *Caught clearly*: the same, counting only complaints marked `!`.
- *Missed*: at least one named task could be tested in both versions, and nothing is caught.
- *Not testable*: no named task could be tested in both versions (no public rows, missing package,
  not a kind of task the tool reads). Reported next to the others and never left out.
- *Still complaining*: complaints that remain after the fix. They are not errors by themselves,
  because a fixed task can have another bug. For false alarms, a random sample of 40 tasks of the
  current code (seed 0, one per different configuration) is run, and every `!` complaint is judged by
  hand from the code and the data: *real*, *intended* or *false*.

**Main number.** Caught clearly, out of the testable held-out cases, with a 95% Wilson interval. If
fewer than 10 held-out cases are testable, the result is called a pilot.

## Added when the code was frozen, before the held-out half

**The half used for building** (28 cases, final code): 11 caught clearly, 5 caught with only a `?`, 9
missed, 3 not testable. This number says little, because checks were added until these bugs were caught.

Changes to the plan: none in the cases, the split or the counts. The tool now also checks groups of tasks
(from cases 4008 and 4154), and the computer that runs the exam has more of the harness's optional packages.

**Prediction for the held-out half.** Clearly caught: about 25% of the testable cases, fewer than in the
other half (44%). Most misses should be mistakes that no reply can show: wrong data, wrong error bars,
names of tasks.

**False alarms.** The 40 tasks were drawn from 2,912 different setups before any of them was run with the
final code. One of them (`coqa`) had been looked at while building.

---

# Results (27 December 2026, code frozen in commit 5a35c85, held-out half run once)

| | Held-out half (35) | Half used for building (28) |
|---|---|---|
| **Caught clearly** (`!`) | **6** | 11 |
| Caught with a `?` only | 3 | 5 |
| Missed | 14 | 9 |
| Not testable | 12 | 3 |
| **Caught clearly, of the testable ones** | **6 of 23 = 26%** (95% interval 13% to 46%) | 11 of 25 = 44% |

The prediction was 25%.

**One count is corrected by hand.** The exam's program counted 4 cases as caught with a `?`. In #4037 the
complaint was gone after the fix only because the tool had less time and asked fewer questions, so it
is counted as missed here. In the nine others the complaint names the bug that was fixed.

**Caught clearly:** #3353 (`aime` rejected right answers that start with a space), #3747 (white space gave
the right option away), #3987 (a group averaged a mark that its members do not have), #3993 (a
lower-is-better metric declared as higher-is-better), #4039 (`4,6,14,15` was fused into `461415`), #4371
(prompts showed `\n` as text). **With a `?`:** #3465, #4075, #4339.

**Missed:** wrong data that agrees with itself (#4229: all labels of `multirc` inverted), prompts that are
only slightly off (#3201, #3239, #3461, #3693, #4045), replies or answers that are rare (#3395, #3795,
#4037, #4675, #4693), configuration read in the wrong way (#3551, #4077) and a grader that can hang
(#3923).

**Not testable:** no public rows on the Hugging Face server (#3589, #3691, #3735, #3887, #4671), a package
missing here (#2983, #3023, #3273, #3921), a tokenizer needed (#3979), no task named (#3035, #4067).
