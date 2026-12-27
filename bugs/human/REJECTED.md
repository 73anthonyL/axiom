# What the builders looked at and did not use

Three agents searched the history of 15 projects. Their notes, joined without changes.

---

# Looked at closely and not used

Projects: MLA = rushter/MLAlgorithms, MFS = python-engineer/MLfromscratch, HML = trekhleb/homemade-machine-learning.

## Failed a rule

- MLA 2c15265: rule 1. Comments, a renamed method and the same convergence test written out as a loop.
- MLA 7856af6: rule 1. A float cast that only matters under Python 2.
- MFS 4206b2c: rule 1. Formatting, renamed attributes and moved tests; no model code behaves differently.
- MFS 94bded5: rule 1. The nearest-neighbour code was tidied; same result before and after.
- HML d63ba6a: rule 1. Changes two images, no code.
- MLA 0964e29 (hinge loss): rule 2. The old call stops with a TypeError.
- MLA fbb7308 (n_classes default): rule 2. The old default stops with a TypeError in np.bincount.
- MLA 2a41d55 (max_features default): rule 2. The old default stops with a TypeError in random.sample.
- MLA 4b3c24d and d398777 (softplus): rule 2. The old versions give overflow or division warnings.
- HML 3cc6f52, polynomial part: rule 2. The old split stops with a shape error for an odd number of columns; the rest of that part is a change of design. The two sinusoid mistakes of this commit are used.
- HML b9683cb (thetas_roll offset): rule 2. The training function before the fix stops with its own ArithmeticError on all 6 datasets (run on 150 rows, one hidden layer of 10).
- HML 5e60652 (constant columns): rule 2. The old code gives division warnings and NaN.
- HML 83c36b3 (float copy in normalize): rule 2. The old code stops with a casting error on integer input; float input is unaffected.
- HML ec55e79 (cost of saturated predictions): rule 2. The old cost gives log(0) warnings; training did not exist yet.
- HML 15d952c (ones column in predict): rule 2. The old predict stops with a shape error.
- MLA b7364b5 (visible units in the RBM): rule 3. The guide the module cites allows probabilities for the reconstruction.
- MLA e253211 (derivative inside the loop): rule 3. The old code is correct, only slower.
- MLA 2417e4d, second part (explained variance ratio): rule 4. The ratio is only logged. The first part is used.
- MLA cd6689c (k-means++ weights): rule 4. Estimated with a numpy re-implementation, 40 seeds and 4 settings, not with the extracted code: no dataset moves by more than 1.5 standard deviations.
- MLA 6b729f0 (which weights are penalised): rule 4. Estimated with a numpy re-implementation at 4 settings, not with the extracted code: at most 0.2 points, 0 of 6 datasets.
- MLA 8f49f66 (replay memory of the DQN): rule 4. Reinforcement learning, no test accuracy on these datasets.
- MFS f129a6f (class index in naive Bayes): rule 4. Same predictions before and after on all 6 datasets, because the labels are 0..k-1.
- HML 04ecea6 (theta_zero step): rule 4. Extracted; the checker said NOT ENOUGH (0 of 6). In a numpy re-implementation 1 of 16 settings moved 2 datasets, the other 15 at most 1.
- HML 1bd9e3d (number of initial centroids): rule 4. Before the fix the training loop was a stub that returned nothing, so there is no score to change.
- HML d804b27 (mean of a single row): rule 4. Only matters when one row is predicted at a time.
- HML c90ef23 (copy before normalising): rule 4. Only protects the caller's array.

## Failed no rule that I know of, but older than the 8 used

- HML b0975d1 (2018-11-03): extracted and checked, ok on 3 of 6 datasets; left out only for the limit of 8.
- MLA 64d7c51 (2018-10-22): not extracted. In a numpy re-implementation it moves 3 of 6 datasets with C=10 and none with C=1.
- MLA aa41a68 (2017-02-15), 6b46afa (2017-01-08), b060229 (2016-12-21), 33d2662 (2016-11-19, split search with tied values), 0c50c21 (2016-11-14), 6efc933 (2016-11-12, boosting update): read, not extracted, not tested.

---

Rules: 1 = an accidental mistake in the project's own code; 2 = silent; 3 = contradicts the method; 4 = changes the score on at least 2 of the 6 datasets.

numpy-ml
- numpy-ml, 41e6a32 (2021-12-25): rule 2, stops with a shape error before the fix.
- numpy-ml, 1e10697 (2021-06-23): rule 1, the classifier is first added there, so there is no earlier version.
- numpy-ml, 7c210a6 (2021-06-01): rule 1, a new feature.
- numpy-ml, ccf6e35 (2021-05-31): rule 1, a new feature.
- numpy-ml, 9ef025f (2021-05-24): rule 4, n-gram vocabulary options, no effect on a classifier for tables.
- numpy-ml, b28bb28 (2021-04-05): rule 2, the plotting script already stops with AttributeError before the fix, and it has no score.
- numpy-ml, 741954b (2021-03-05): rule 2, the wrongly restored layer stops with an error when used.
- numpy-ml, 0bd908a (2020-06-21): rule 1, a refactoring.
- numpy-ml, 4f37707 (2020-06-20): rule 3, tie-breaking between neighbours, both choices are valid.
- numpy-ml, c70e14c (2020-05-09): rule 1, a preferred convergence condition.
- numpy-ml, be8ae23 (2020-04-18): rule 2, the layer's own update always stops with AttributeError, so it cannot be trained in either version.
- numpy-ml, d0bef8d (2019-12-19): rule 4, measured with sequences of 4 and 8 steps, changes of about 0.7 points at most.
- numpy-ml, 9f36064 (2019-09-11): rule 2, stops on the maximum of an empty array.
- numpy-ml, 4aacd92 (2019-08-12): rule 4, only the derivative at exactly 0 changes.
- numpy-ml, 3bef555 (2019-07-29): rule 4, the function is used only in tests.
- numpy-ml, dedebd8 (2019-07-21): rule 2, shape mismatch.
- numpy-ml, af6c0aa (2019-07-14): rule 4, measured, identical scores for penalty weights in the documented range.
- numpy-ml, 8a15065 (2019-07-13): rule 2, warns about a division by zero.
- numpy-ml, 4dce7de (2019-07-12): rule 1, another parametrisation of the kernels.
- numpy-ml, bea2967 (2019-07-11): rule 2, shape error unless there are two columns.
- numpy-ml, 405af64 (2019-07-09): rule 4, mathematically equal.
- numpy-ml, f39d4f4 (2019-07-08): rule 2, stops with an error before the fix.
- numpy-ml, 3cc1a35 (2019-07-07): rule 4, a second derivative used only by a generative model.
- numpy-ml, 151b549 (2019-07-06): rule 2, stops with an error before the fix.
- numpy-ml, 059d0e2 (2019-05-05): rule 1, extends a layer to more dimensions.
- numpy-ml, 4f8b518 (2019-04-29): rule 2, AttributeError.
- numpy-ml, 46f8fba (2019-04-28): rule 2, ZeroDivisionError once the history is long enough.
- numpy-ml, 98612d4 (2019-04-12): rule 1, an added argument.
- numpy-ml, b6fdb16 (2019-04-10): rule 2, the old optimizers stop with an error.

ML-From-Scratch
- ML-From-Scratch, 19b7c25 (2019-10-06): meets the four rules, but the version before the fix uses uninitialised memory, so the same seed gives different scores (measured).
- ML-From-Scratch, d8d8660 (2018-05-03): rule 4, the same value computed more simply.
- ML-From-Scratch, f078fc3 (2018-01-23): rule 2, one measured run before the fix stopped with LinAlgError; both versions also use uninitialised memory and do not repeat.
- ML-From-Scratch, da90aa1 (2018-01-22): rule 4, the same result.
- ML-From-Scratch, 193032c (2018-01-12): rule 4, by reading: only layers frozen during training behave differently, and a plain classifier has none.
- ML-From-Scratch, dba1ef0 (2017-10-04): rule 3, only the place of a small constant changes.
- ML-From-Scratch, 210620d (2017-10-04): rule 2, division by zero before the fix.
- ML-From-Scratch, e141f0e (2017-10-01): rule 4, no effect on the score.
- ML-From-Scratch, c75b1a3 (2017-09-26): rule 4, measured with four settings (8 or 20 trees, depth 1 or 2, learning rate 0.2 to 1), at most one dataset changes enough.
- ML-From-Scratch, 9f88013 (2017-09-18): rule 2, the returned gradient has the wrong shape for a preceding layer, and is unused if the layer comes first.
- ML-From-Scratch, 98d2472 (2017-09-18): rule 4, no effect on the score.
- ML-From-Scratch, 6e76164 (2017-09-18): rule 2, NameError.
- ML-From-Scratch, f4f2d60 (2017-09-15): rule 2, stops with an error before the fix.
- ML-From-Scratch, bc6075f (2017-08-16): rule 1, gradient clipping, a preference.
- ML-From-Scratch, b3ee016 (2017-05-04): rule 4, no effect on the score.
- ML-From-Scratch, dbcfd14 and 4724d75 (2017-03-27): rule 4, the scale of a correlation matrix, no effect on the score.
- ML-From-Scratch, d341f4c (2017-03-06): rule 2, stops with an error before the fix.
- ML-From-Scratch, 5f5cd41 (2017-02-22): rule 3, the version after the fix is not the method either.
- ML-From-Scratch, a8dc0d5 (2017-02-20): rule 1, new options.
- ML-From-Scratch, d395048 (2017-02-19): rule 2, stops with an error before the fix.
- ML-From-Scratch, 6746f2c (2017-02-17): rule 4, no effect on the score.

Not rejected, only not reached or over a limit (not measured)
- ML-From-Scratch, d801297 (2017-08-09): would be the fourth from mlfromscratch/utils/layers.py.
- ML-From-Scratch, older than the eight delivered: 5890fb9, 78921ef, c3b8c45, 3a63bd5, 90366ef, e12b2d8, 0f0315e, 7c4bbfb, e5d41e9, 64b93ff, ea22bee.

---

# Candidates looked at closely and not used

Rules: 1 = an accidental mistake by a person in the project's own Python code; 2 = silent;
3 = contradicts the method it claims to implement; 4 = moves the score on at least 2 of the 6 datasets.
"Run" means both versions were extracted and scored; "from the diff" means the decision was made by reading.

## Rule 4, run

- imbalanced-learn 2859cb0: rule 4. 1 of 6 with the sampler pipeline fixed beforehand. Borderline: 1 to 3 at other imbalance shares.
- imbalanced-learn a8e44ae: rule 4. 0 of 6.
- imbalanced-learn 2f6b1f6: rule 4. 0 of 6.
- imbalanced-learn 61cace9: rule 4. 0 of 6.
- imbalanced-learn 6622afb: rule 4. Two mistakes, tested separately: 1 of 6 and 0 of 6.
- imbalanced-learn 599e24f: rule 4. 0 of 6.
- imbalanced-learn 703cee1: rule 4. 0 of 6.
- imbalanced-learn c630df3: rule 4. 0 of 6 in both samplers it touches (1 of 6 with the second mode of one of them).
- mlxtend c99e0c6a: rule 4. 0 of 6 in five settings within the time limit, 1 of 6 in another.
- metric-learn 130cbad: rule 4. 0 of 6 at 15 iterations, 1 of 6 at 30.
- metric-learn 4b889d4: rule 4. 0 of 6, tested on the code of 187b59e.

## Rule 4, by reasoning or from the diff, not run

- mlxtend aec5f512: rule 4. Needs a constant column, which only one of the 6 datasets has.
- imbalanced-learn 3c6d232: rule 4. Needs a median deviation of 0, which did not occur on any of the 6 datasets (seed 0).
- imbalanced-learn d8472f4: rule 4. Only the out-of-bag score is affected.
- mlxtend 0b1e4318, from the diff: rule 4.
- mlxtend bb95d13b, from the diff: rule 4.
- mlxtend cdfd316c, from the diff: rule 4.
- mlxtend 0abf7101, from the diff: rule 4.
- metric-learn bb0a70a, from the diff: rule 4.
- metric-learn 49b811d, from the diff: rule 4, probably also rule 2.
- metric-learn c5ca3a3, from the diff: rule 4, probably also rule 2.
- DESlib 39c3ed4, from the diff: rule 4 (likely, not measured).

## Rule 2, from the diff

- mlxtend 71db19f3: rule 2.
- mlxtend 2afdf2a6: rule 2.
- metric-learn 0370198: rule 2.
- metric-learn 66deb6b: rule 2.
- metric-learn efba316: rule 2 (likely, not measured).
- metric-learn e739239: rule 2 (likely, not measured).
- DESlib 77d0ccb: rule 2.
- DESlib 8eeca29: rule 2. The old code raises a RuntimeWarning.
- DESlib 3124731: rule 2. The old code stops with a shape error.

## Rule 1, from the diff

- mlxtend f65e9ad7: rule 1.
- mlxtend 51dc754c: rule 1.
- mlxtend 41a5453b: rule 1.
- imbalanced-learn 9b31677: rule 1.
- imbalanced-learn 1130324: rule 1. Change of a parameter.
- imbalanced-learn 3444430: rule 1. Change of a parameter.
- imbalanced-learn 5e56e88: rule 1. Adaptation to a new scikit-learn.
- metric-learn 09dcd56: rule 1. Known and marked as open in the old code, so not an accident.
- metric-learn 8518517: rule 1, probably also rule 4.
- metric-learn 7102bc5: rule 1. Compatibility.
- metric-learn 7700529: rule 1. Error message only.
- DESlib 74157d9: rule 1, probably also rule 4.
- DESlib 673d535: rule 1, probably also rule 4.
- DESlib cddc30f: rule 1, probably also rule 4.
- DESlib 88c1552: rule 1, probably also rule 4.
- DESlib f8e72ba: rule 1. Restructuring without a mistake.
- DESlib e503aca: rule 1. Restructuring without a mistake.
- DESlib f4619e4: rule 1. Restructuring without a mistake.
- DESlib a22defa: rule 1. Restructuring without a mistake.

## No rule failed: older than the ten most recent, so past the limit

These look like qualifying mistakes from the diff, but they were not extracted or scored, so rules 2 and 4 are unchecked.

- mlxtend cc903130 and 7287c5c7 (2018-12-03)
- imbalanced-learn 07b4253 (2018-11-06)
- metric-learn efeab88 (2018-08-18), b60b72b (2018-08-16)
- DESlib 1dd461e (2018-07-20); 6d4af36 is an earlier, incomplete fix of the same mistake
- DESlib c537627 (2018-04-06), 7a8973f (2018-03-27)
- imbalanced-learn 2f7e4e5 (2017-10-14), f4753f2 (2017-06-26), dd0526c (2017-04-03)
- metric-learn 12b781e (2017-05-16)

Not searched for the same reason: the mlxtend classifier, regressor and cluster commits of 2015 to 2017, and the rest of the
DESlib commits of 2018.
