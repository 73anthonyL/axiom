# Recent fixes the builders looked at and did not use

Their notes, joined without changes. One collected case was set aside before the freeze: MLAlgorithms
2417e4d (PCA), because the second exam already used the same fix.

---

# Candidates looked at and not used

Only the interval, series and distance code that a classifier can be built on was considered. "Read" means the
rule was judged from the diff and the history, without building and checking a case.

## aeon

- aeon b4999875 (2026-12-13), predict_proba of the default clusterer: rule 5. Until 0b0d2e14 (2024-07-02) the labels were used as column numbers directly, which was right.
- aeon b977d8aa (2026-12-08), sampling in the random dilated shapelet transform: rules 2 and 4 (read). The inf comparison goes wrong only under numba fastmath; the other mistake (masking wraps round to the end of the series) only changes which random windows are drawn. Plain Python is also far too slow for it.
- aeon 4f912f53 (2026-12-07), bounding matrix of the pairwise derivative DTW: rule 5. Until 9e36ed71 (2024-04-17) the pairwise function used the length of the derivative, which was right.
- aeon dbf14880 (2026-12-04), border of the ERP cost matrix: rule 5. The project's ERP of 2019 to 2022 (sktime/distances/elastic.py and elastic_cython.pyx) added the gap costs up along the first row and column. It had other faults, so this is a judgement.
- aeon e5609aac (2026-11-29), missing low-pass LOESS step in STL: not needed, later fixes filled the number asked for (no rule failed).
- aeon 7c42c8fb (2026-11-29), border of the EDR cost matrix: not needed, later fixes filled the number asked for (no rule failed; the versions of 2021 and 2023 that were read have the mistake).
- aeon 1510ad27 (2026-11-20), axis of sliding_windows: not needed, later fixes filled the number asked for (not built).
- aeon d423f3b6 (2026-11-09), values after the last knot in STL with a jump of 3 or more: not needed, later fixes filled the number asked for (not built).
- aeon dd78c878 (2026-12-27), threshold on the variance instead of the standard deviation of a window: rule 4. In the checker's standardised data at most 32 of the 13,000 to 486,000 windows of a data set lie between the two limits.
- aeon af45a61c (2026-12-04), near-constant windows in SFA: rule 4 (read), such windows do not occur in the data.
- aeon d34efe11, near-constant series: rule 4 (read).
- aeon c75117d2, near-constant series: rule 4 (read).
- aeon 4c436ab9 (2026-12-21), identical shapelets in different channels: rule 4 (read).
- aeon 6c9cc074, constant offset in a log loss: rule 4 (read), the selection stays the same.
- aeon b3df254d, all weights zero: rule 4 (read).
- aeon 97c8897b, search of a series against itself with k = inf: rule 4 (read).
- aeon 9af6d15f, only with more than one job: rule 4 (read).
- aeon 49f7a34d, float32 overflow: rule 4 (read).
- aeon 32afd7b4, imputer with a callable: rule 4 (read).
- aeon c745fa36 (2026-11-15), alignment paths of derivative DTW: rule 4 (read), distances are unchanged.
- aeon f071e565 (2026-12-19), series of unequal length: rule 4 (read).
- aeon 1515ce0e, ARIMA prediction for another series: rule 4 (read).
- aeon bdb651ed, KPSS test: rule 4 (read).
- aeon b06521b6 (2026-11-29), empty segments in the random segmenter: rule 4 (read), a random baseline that no classifier here would use.
- aeon 53e2da1d, 946de733, 88a8caff, 870e306c, 9787496c, 5a347149, 88e07432, 43022d6c, 0c6402dd, 1be15d55, f39d581f, 5386a60a: rule 2 (read), an error, a warning or an endless loop.
- aeon e84a1d99 (2026-11-21), all-NaN output of robust STL: rule 2 (read), only under numba fastmath.
- aeon 5827c333, 0a7b3ec1, bde2d3bc, 2dbdfdef, b41d5538, a1294c63, c2c4732e, c5538921, c88bfb27, d2c7f010: rule 1 (read), interface, option, state or data type changes.
- aeon d4a27b64, d7217fd6: rule 1 (read), they only add a clear error.
- aeon e97dadc3, 09edc6e2 (TensorFlow), 1a87688b (torch), 98c13323 (pyod): the libraries are not installed.

## tslearn

- tslearn 1123728 (2026-12-17), soft-DTW values squared in the k-means inertia: rule 5. The version of 2017-06-28 (ed9f19a) set squaring off for soft-DTW, which was right.
- tslearn 70f358d (2026-12-14), max_iter_barycenter not passed on: rule 5. The version of 2017-08-17 (afe5c7e) passed it on.
- tslearn 30ef9f5 (2026-12-07), soft-DTW matrix with gamma = 0 not squared: rule 5. Before 4cf2840 (2026-07-29) soft_dtw returned the squared cost for gamma = 0.
- tslearn 5215594 (2026-12-07), soft-DTW barycenter with gamma = 0: rule 1 (read), it adds a case that the function did not handle.
- tslearn b8fd413 (2026-12-01), LCSS with a constraint: not needed, later fixes filled the number asked for (not built, rule 5 not finished).
- tslearn 68bd301 (2026-12-01), gamma="auto" in the time series SVM: not needed, later fixes filled the number asked for (not built, rule 5 not finished).
- tslearn 0916853 (2026-11-26), k-Shape fit does not normalise its input: not needed, later fixes filled the number asked for (not built, rule 5 not finished).
- tslearn 785f250 (2026-11-23), stale inertia in k-means: not needed, later fixes filled the number asked for (not built).
- tslearn d0708f2, a7f1df1, ef6bcea: not needed, later fixes filled the number asked for (not built).
- tslearn 05c5d47 (2026-12-02), LCSS without a constraint: rule 5, the mistake was added on 2026-12-01.
- tslearn 6ef5cd7 (2026-12-17), integer initial centres in k-Shape: rule 4 (read).
- tslearn 28702ed, deb0cc1, b6087c0, cd4f522: rule 4 (read), zero distances, searches of the data against itself, failed starts.
- tslearn 1ae6a65, 89b66a8, 7e586da, 06a9e26: rule 4 (read), only missing values or unequal lengths.
- tslearn 4a7841c, 6c1c6e5, 5fcad2e, 4461d37, c995ca7: rule 1 (read), compatibility, shape checks or speed.
- tslearn 8c59b4b, d7c5d36 (Keras), c590477, ab92aae (torch): the libraries are not installed.

---

# Candidates looked at closely and not used

Format: project, commit (date), what it fixes: rule it failed and why. "Not run" means that the verdict comes from reading the code.

## Failed rule 4 after a run of the checker
- category_encoders fcc4d10 (2026-12-24), sigma search of the binary James-Stein model: rule 4. No dataset moved (largest change +0.2 points). The old search failed in 2 of 300 random contingency tables, so the one allowed change of settings was not used.
- ngboost 6611bff (2026-12-23), partial_fit refitted the start values and kept the old trees: rule 4. First settings, five random batches: 0 datasets moved (+1.7 -1.5 +0.3 +0.4 +2.1 +0.5 points). Changed once to batches with a changing class mix, because equal batches give nearly equal start values: 1 moved (+1.6 -0.0 +2.1 +0.2 +2.0 +2.7).
- category_encoders c52ce24 (2026-12-17), the same seeded training noise for every encoded column (tried with WOEEncoder): rule 4. First settings: 0 moved (-0.5 -1.0 +0.1 -0.3 -0.8 +0.8). Changed once to a nearly unpenalised logistic regression, because its own penalty hid the noise: 1 moved (-0.3 -1.5 -0.1 -0.4 -1.5 +0.5). Rule 3 is also weak: the docstring does not say that the noise is independent between columns.
- causalml 5ea325e (2026-12-12), hard 0/1 predictions in the pseudo-outcomes of BaseDRClassifier: rule 4. First settings, ridge effect models: 0 moved (all within 0.6 points). Changed once to regression trees, because a linear model averages the noise of the pseudo-outcomes away: 0 moved (largest -1.3).

## Failed rule 1 (not an accident in the project's own Python model code)
- ngboost 45ab11f (2026-12-23), sample weights in the start values: rule 1. A comment of the authors names the gap, so it is a known missing feature.
- scikit-learn 489c90fb5 (12-17), e588a6a60 (12-15), 798630b1e (11-24), 844afdbd6 (12-08), cd808aafa (12-21), cd9d8243f (12-18), coordinate descent: rule 1. The code exists only in Cython.
- causalml 498be78 (12-25), 8d7135d (12-22), cf9fd07 (12-24), 2ac875a (12-26), a355f8a (12-26), bf81aa3 (12-25), uplift and causal trees: rule 1, code that needs Cython. The trees are grown by a Cython kernel, also where the mistake itself was in the Python wrapper (498be78).
- causalml 609562c (12-24), 7a068bd (12-12), 02b42c4 (12-26), generators of synthetic data: rule 1. Not model code.

## Failed rule 2 (not silent)
- scikit-learn 6ba62a10e (2026-12-18), graphical lasso with mode="lars" used plain least angle regression: rule 2. In 120 random problems with the installed release, which has the old code, every result that differed from mode="cd" by more than 1% came with a ConvergenceWarning or a FloatingPointError. The tolerance change for mode="cd" in the same commit: rule 4, not run.
- causalml 75b9492 (2026-12-25), F and LR filters on binary and constant features: rule 2. The LR filter raised LinAlgError; the F test of statsmodels warns about rank-deficient constraints (from knowledge of statsmodels, not run).
- causalml 9bd5cb7 (2026-12-12), column count of OneHotEncoder.transform: rule 2. The changed width raises an error in the next model.
- ngboost 599e1d8 (2026-11-23), T distribution: rule 2. Fits ended in an error about NaN.
- category_encoders 6c03bc0 (2026-11-23), infinite evidence for pure categories: rule 2. log(0) gives a RuntimeWarning.
- scikit-learn 19ca9c861 (2026-11-11), top bin of KBinsDiscretizer: rule 2. It warns that bins are removed. Probably rule 5 too (release 0.20 kept all edges; from memory, not verified).

## Failed rule 3
- ngboost 2893732 (2026-11-30), mean of LogitNormal by quadrature: rule 3. The old Monte Carlo mean was an approximation, not a contradiction; it also needs sympy.

## Failed rule 4 by reading (not run)
- causalml, only metrics, standard errors, averages of effects or sensitivity analysis: 32bdf50, ac371c3, b029a5d, 1c288f8, 211800e, 47cb67a, a811217, 01f4b60, 5246e1d, 2cc2487.
- causalml, only state left over after a refit, set_params or a bootstrap: e5bd471, 5bd2920, 70a85b1, 56f1b69, ffded02, b6cc9f5.
- causalml c8ad9fa (2026-12-24), clip bounds below 0.001: matters only for propensities outside 0.001 to 0.999.
- causalml b1e2f1e (2026-12-23), exact matches at zero caliper: matters only for identical rows. 98a1f39 (2026-12-12), transformed statistics in the score of MatchOptimizer: no difference for the default transformation, the mean.
- ngboost 3ede343 (small Gamma targets), f502c4e (censored tail), 15b125e (max_iter=0), 901056f (importances of stumps): all 2026-12.
- category_encoders 10e471e, 4adeeba, 2991ef8, f7ee1c5, cbad716, 24b7ca8, 811e1a9, 55a6d93, and the fixes for missing values, column names and number types: no effect on complete data with ordinary types.
- scikit-learn 45409a53c (temperature scaling with labels other than 0..k-1), 2bd2297bd, b16165a48, 4288ad562, 6e37063f7, 532ffb2ce, 92040160d: no effect on this kind of data or on the predictions.
- fairlearn 20ca90d (2026-11-20), points exactly tol apart in ThresholdOptimizer: matters only at the rounding limit.
- fairlearn f75ec4c (2026-11-16): a rewrite without a change in behaviour.

## Failed rule 5
- category_encoders 82e52ff (2026-12-12), sampling noise in the between-category variance of James-Stein: rule 5. The line was itself added on 2026-12-06 by 8d2e733.
- scikit-learn 0c6be4253 (2026-11-24), line search of Newton solvers: rule 5. It goes back to earlier code.

## Not used because eight more recent fixes qualified
- category_encoders 8d2e733 (2026-12-06), independent James-Stein model with variances instead of squared standard errors: qualifies. It was built and passed (first settings; change -0.2 -1.5 -0.9 +1.0 +0.0 +0.7 points, 4 moved). The fixed version still has the flaw that 82e52ff corrected.
- Read, not built, no verdict on rule 4: category_encoders a8a9b46 (12-12, order in GrayEncoder) and f0b2da4 (11-23, hierarchy priors of TargetEncoder); causalml 321d0dc (12-01, propensities of the R-learner), 089a882 (11-28, PolicyLearner.predict_proba), a028efd (11-26, matching), 9a28a10 (11-24, clip bounds of a user's propensity model); scikit-learn 30d4e8d63 (11-27, step size of SAG with sample weights) and 874924102 (11-03, early stopping of histogram boosting).

---

# Candidates not used

One line each: project, commit, date, title, rule failed, reason. Judged by reading the change, without
running it, unless the line says 'run'. A candidate that fails several rules is listed under the clearest one.

## Not a failure: more qualified than the limit of eight allows, newest fixes taken first (4)

- river b1332d35 (2026-11-10, Fix additive seasonal initialization in Holt-Winters (#2086)): no rule failed; run: passed rule 4 after one settings change (first columns scaled to 1..2: -0.3 0.0 -0.3 0.0 +0.2 -0.2, NOT ENOUGH; then standardised columns: -8.8 -0.2 -6.5 -3.0 -4.7 -13.5, ok); oldest fix of the nine that passed, so over the limit of eight
- sktime 6d5fd41e (2026-11-08, [BUG] fix `SquaredDistrLoss` using `log_pdf` instead of `pdf` (#11750)): rule 4 not tested; not run; meets rules 1, 3 and 5 by reading, rule 2 doubtful (part of the native path raises on a flat index); older than the eight used
- FLAML 1f8038e (2026-11-06, Fix default R2 target order for time-series scores (#1654)): rule 4 not tested; not run; default R2 called with target and prediction swapped; older than the eight used
- mljar-supervised 5d8163d (2026-11-03, Use mean fold validation scores and preserve repeated-CV artifacts): rule 4 not tested; not run; k-means feature files overwritten across repeats; older than the eight used

## Rule 1: not a mistake of the kind wanted (compatibility, speed, validation, new behaviour, design) (26)

- mljar-supervised 65dccf4 (2026-12-14, Fix scikit-learn compatibility and update CI assertions for Golden Features): rule 1; compatibility
- mljar-supervised b6a31ad (2026-11-27, Prepare RC21 validation, TFM search and ensemble policies): rule 1; release preparation, search policy
- mljar-supervised 335bb10 (2026-11-03, Complete folds before budget decisions and repeat small-data CV): rule 1; change of design
- mljar-supervised 18ac16c (2026-11-05, Select shared RealMLP checkpoints across CV folds for beta 6): rule 1; change of design
- mljar-supervised 0b36572 (2026-11-03, Restore target-only preprocessing and correct full-context resource checks): rule 1; change of design
- mljar-supervised f697b64 (2026-12-10, Enable unanimous Golden Features in Compete and fix reporting and reload checks): rule 1; new default, reporting
- mljar-supervised 2369d68 (2026-12-01, Use ordinary eight-fold CV for automatic fairness training): rule 1; change of design
- mljar-supervised b887306 (2026-11-30, Use sampled 8x8 validation and mean-fold ensembles in RC21): rule 1; change of design
- FLAML 3495174 (2026-12-19, Fix CI: scikit-learn 1.10 LogisticRegression params and pre-commit action pinning (#1720)): rule 1; compatibility
- FLAML 5dd66e6 (2026-12-01, fix: reject binary tasks with incompatible target classes early (#1685)): rule 1; validation
- FLAML 4c0cec1 (2026-12-21, fix: don't add pred_time_limit to the caller's metric_constraints list (#1715)): rule 1; changes the caller's list, results unchanged
- FLAML 8dfb72e (2026-12-24, fix(time_series): avoid reusing stale dates when formatting predictions (#1736)): rule 1; output formatting
- FLAML 38b4744 (2026-12-01, Open source the internal Fabric AutoML fork (#1545)): rule 1; import of a large internal version, read only in part
- skrub f3b7170 (2026-12-10, Fixing various deprecation issues and spurious problems (#2491)): rule 1; deprecations
- skrub 250c286 (2026-11-12, fix grid search for unsupervised estimators with default score (#2419)): rule 1; new support for estimators without labels
- skrub 996542e (2026-12-07, Make `GapEncoder.transform` cost independent of the training set size (#2433)): rule 1; speed
- river 8b8d05fc (2026-12-08, Use a min-heap for TimeRolling (#2150)): rule 1; speed
- umap 22a0346 (2026-12-09, Use safeguarded Newton iteration in smooth_knn_dist): rule 1; other solver, same equation
- umap 1005e9f (2026-12-09, Parallelize the single-threaded steps around the kNN search and layout): rule 1; speed
- umap 63c049e (2026-12-09, Enhance performance of recursive initialization and layout optimization): rule 1; speed
- umap 3310f10 (2026-12-14, Start layouts at their force-balance scale (init_rescale="balance")): rule 1; new option
- umap 96a5018 (2026-10-24, Stop documenting two required simplicial_set_embedding args as optional): rule 1; documentation, committed 2026-10-24
- hdbscan e60c399 (2026-11-17, Compute all-points distance memberships without per-point allocations): rule 1; speed or memory
- hdbscan 9599002 (2026-11-13, Compute DBCV mutual reachability without stacking matrices): rule 1; speed or memory
- hdbscan 53e5bce (2026-11-18, Also reject incomplete or narrow hierarchies in condense_tree): rule 1; validation of the input
- hdbscan 1b782cc (2026-11-18, Reject malformed hierarchies before the unchecked walk): rule 1; validation of the input

## Rule 2: not silent (31)

- MLAlgorithms 0964e29 (2026-11-15, Fix elementwise hinge loss and test values and gradients): rule 2; run: the old code raises TypeError
- pyod ebf855a (2026-11-12, Drop degenerate components before weighted PCA scoring): rule 2; the old code raised a ValueError (since 8788486, 2026-10-07)
- pyod e9280ba (2026-11-16, fix: keep unifying probabilities finite when scores do not vary): rule 2; NaN with a warning
- pyod 9a9d882 (2026-11-16, fix: preserve NaN scores when unifying a constant fit): rule 2; follow-up of e9280ba
- pyod 4738f52 (2026-12-16, Fix predict_proba for single-class y and constant training scores): rule 2; follow-up of e9280ba, and an error for a single class
- pyod 8f92e41 (2026-11-14, Size predict_proba output by the decision scores so list input works): rule 2; raised an error for lists
- pyod ee6af48 (2026-12-16, Reject a single training row in LSCP): rule 2; raised an error later on, now earlier
- FLAML 4aa0640 (2026-12-04, fix(default): transform features once in forest classifier predict (#1693)): rule 2; categories: the second pass warns that values are 'unseen at fit time'; dates: raised an error; numbers: no effect
- FLAML 3c02c52 (2026-12-26, fix(time_series): handle negative targets in multiplicative Holt-Winters fits (#1750)): rule 2; statsmodels refuses such data with an error
- FLAML 7d4c30b (2026-12-23, Fix zero-support rows in norm_confusion_matrix (#1728)): rule 2; NaN with a warning
- FLAML ada1c4d (2026-12-21, Fix overflow in Tune averages for NumPy scalar metrics (#1708)): rule 2; overflow warning
- FLAML 9a8e7bf (2026-12-25, Fix TimeSeriesDataset.to_univariate for multiple targets (#1741)): rule 2; raised an error
- FLAML 5f950e8 (2026-12-22, Default missing optional tolerances and targets in lexico_objectives (#1725)): rule 2; raised an error
- FLAML e3abe07 (2026-12-26, fix(time_series): avoid recursion limits in long sklearn forecasts (#1748)): rule 2; recursion error on long horizons
- FLAML 97a005e (2026-12-25, fix(time_series): handle datasets without categorical regressors (#1735)): rule 2; raised an error
- FLAML 5d80099 (2026-12-25, Treat sample_weight=None as omitted in AutoML holdout splits (#1743)): rule 2; sample_weight=None; raised an error or had no effect
- sktime b2024a4f (2026-11-27, [BUG] Fix NaiveForecaster predictions when sp=None (#11988)): rule 2; raised a TypeError
- sktime 3c0524fd (2026-11-06, [BUG] fix `NormalHedgeEnsemble` crash when no estimator has positive regret (#11428)): rule 2; crash
- sktime bfb258c1 (2026-12-17, [BUG] fix AutoETS predict_quantiles and predict_interval for fh not starting at 1 (#12294)): rule 2; raised an error
- sktime 6807d072 (2026-12-03, [BUG] fix AutoETS predict_interval for multiplicative models (simulate_kwargs) (#11469)): rule 2; raised an error
- sktime dc811259 (2026-11-27, [BUG] fix `ExpandingCutoffSplitter` failing with integer `fh` (#11983)): rule 2; raised an error
- sktime 851caed6 (2026-11-07, [BUG] fix default `evaluate_by_index` of forecasting metrics crashing with `sample_weight`): rule 2; crash
- river deb517ba (2026-12-02, Make StaticQuantizer robust to constant rows (#2134)): rule 2; raised an error on constant rows
- umap 443d503 (2026-12-16, Skip disconnected training points when transforming new data): rule 2; NaN coordinates, refused by any classifier behind it
- umap 4bdf5bf (2026-11-14, Allow sparse precomputed rows with exactly n_neighbors distances): rule 2; raised an error
- umap 8cb60a4 (2026-11-18, Densify sparse block sums in precomputed average-linkage component_layout): rule 2; raised an error
- umap 826d734 (2026-11-14, Fix parametric batch gathering for large NumPy arrays): rule 2; failed for large arrays; also needs TensorFlow
- skrub 98c95de (2026-11-02, FIX - SquashingScaler: large finite outliers were mapped to 0 (overflow in _soft_clip) (#2): rule 2; overflow warning, only for values near the largest float
- skrub e9956d2 (2026-11-18, FIX strip surrounding whitespace in polars to_float32 (#2430)): rule 2; raised an error, polars only
- skrub 5ef632d (2026-11-18, FIX - DatetimeEncoder: do not fail on polars Date columns (#2432)): rule 2; raised an error, polars only
- skrub ad689ab (2026-11-30, FIX - ToDatetime: parse "Z"-suffixed and "+HH" offset strings with polars (#2456)): rule 2; raised an error, polars only

## Rule 4: no change of the score expected, or not shown (36)

- umap 5bf8180 (2026-11-30, Exclude disconnected distances from UMAP transform bandwidth): rule 4; run, two settings: 15 neighbours, cut at the median distance: only d5 +1.0; 30 neighbours, cut at the 10th neighbour's distance: only d5 +0.8
- umap f19f75c (2026-12-13, Count zero edge distances as zero in the densMAP radii): rule 4; needs duplicate rows and densMAP
- umap 8850c4b (2026-12-17, Prepare umap-learn 0.6.1 with release fixes and regression tests): rule 4; needs duplicate rows (unique=True)
- umap 1c1442e (2026-12-13, Use the deduplicated rows in inverse_transform for unique=True models): rule 4; inverse_transform of unique=True models, needs duplicate rows
- umap ae26015 (2026-11-04, Include the principal-angle wrap chain in gaussian_energy_grad[4]): rule 4; gradient of a Gaussian metric, 2-D output space only
- umap 2b13b35 (2026-11-30, Respect UMAP disconnection distance when updating the neighbor graph): rule 4; only UMAP.update together with a disconnection distance
- umap 0d34d2e (2026-11-30, Keep UMAP transform initialization when no epochs remain): rule 4; only when no epochs remain
- umap d2e943a (2026-11-20, Return early for empty strings in levenshtein_myers_ascii): rule 4; string distance, empty strings
- umap aa856d5 (2026-11-11, Make knn_dists contiguous in fuzzy_simplicial_set): rule 4; memory layout, same result
- umap f64a423 (2026-11-11, Pad recursive-init anchor to n_components when PCA yields fewer axes): rule 4; only when fewer columns than output dimensions
- umap 855d7c5 (2026-12-16, Leave disconnected vertices out of inverse_transform): rule 4; inverse_transform with disconnected points
- FLAML 1ef7573 (2026-12-26, Keep quantized integer configs inside the search space bounds (#1667)): rule 4; quantised integers outside the search range, no effect expected on a score
- FLAML dc77125 (2026-12-26, Check metric constraints when the constrained metric is exactly zero (#1671)): rule 4; constraint skipped only when the metric is exactly 0
- FLAML b96ecd4 (2026-12-04, fix(automl): preserve SVC random state during sklearn cloning (#1679)): rule 4; random state of an SVC, no effect on labels expected
- FLAML 8dc07de (2026-12-04, fix: keep unordered categorical choices intact in FLOW2 local search (#1680)): rule 4; only categories of mixed types
- FLAML 17a879d (2026-12-25, Keep sklearn forecasts aligned with shuffled request dates (#1732)): rule 4; only requests with shuffled dates
- FLAML 1e50137 (2026-12-25, fix(time_series): pair DataFrame targets with feature rows by position (#1737)): rule 4; only pandas targets with another index
- FLAML e0b8f0c (2026-12-26, fix: keep the full learner name in get_output_from_log (#1749)): rule 4; name in a log reader
- FLAML 3f97067 (2026-12-25, fix: keep the inclusive qlograndint upper bound in OptunaSearch.convert_search_space (#174): rule 4; one end point of an Optuna range (Optuna not installed)
- FLAML f009b15 (2026-12-23, fix: pass tune.run's lexico_objectives to a given CFO searcher (#1716)): rule 4; options of a searcher given from outside
- river 5324f3a7 (2026-11-30, Fix numerical stability in streaming and batch statistics (#2126)): rule 4; numerical stability only
- river d62ebc67 (2026-11-13, Fix RMSLE reversion in rolling windows (#2100)): rule 4; a metric in rolling windows, no natural classifier
- pyod cd74ae3 (2026-12-16, Keep LSCP parameters as given and load v3.6.9 pickles): rule 4; parameters overwritten by fit, only for out-of-range settings
- pyod 5e180bc (2026-11-14, Raise ValueError when HBOS scores X with a different number of features): rule 4; only test rows with another number of columns
- mljar-supervised d716924 (2026-11-02, Prepare b4 training and preserve fitted feature identities): rule 4; importance of features that some learners lack
- skrub 4faa3a4 (2026-11-30, FIX - optuna: sample choose_float/choose_int on their n_steps grid (#2473)): rule 4; Optuna backend only (not installed)
- skrub ce3b03b (2026-11-07, FIX - SessionEncoder: do not truncate sub-second gaps with polars (#2337)): rule 4; sub-second gaps in polars time stamps
- skrub d44acb4 (2026-11-10, FIX - do not count NaN as a distinct value in polars n_unique and unique (#2417)): rule 4; NaN counted as a value, polars only
- sktime ea1bbd6c (2026-12-20, [BUG] fix `MeanSquaredLogError(square_root=True)` returning MSLE, and 1D vs single-column ): rule 4; forecasting metric, no natural classifier
- sktime 3a1b1ee3 (2026-11-08, [BUG] Fix `MeanSquaredError.evaluate_by_index` returning wrong values for RMSE (#9575)): rule 4; forecasting metric by index, no natural classifier
- sktime 6598eec7 (2026-11-08, [BUG] fix NaN and Inf detection logic in global pooling reduction forecasters (#11521) (#1): rule 4; only series with missing or infinite values
- sktime 92aa965f (2026-11-07, [Bug] Fix imputer._init_ method in "forecaster" equality check. (#11690)): rule 4; only an unusual spelling of the method name
- sktime bdaf9cc8 (2026-11-08, [BUG] Fix timestamp midpoints in `TimeBinAggregate` on `pd.DateTimeIndex` (#11737)): rule 4; time stamps of bins
- sktime 61e755e8 (2026-11-08, [BUG] fix early classifier `_state` handling and add some missing doctest test skips (#117): rule 4; state of a reused early classifier
- pyod be31a67 (2026-12-16, Keep SOS scores finite when the perplexity cannot be reached): rule 4; run on small artificial data only: every score becomes NaN, but only when more rows are identical than the perplexity allows (five or more); binary and coded columns without such repeats gave no NaN
- pyod 5f89fd3 (2026-12-16, Drop constant channels in MatrixProfile): rule 4; every score becomes NaN, but only for a series of several channels with a constant one; no natural classifier with that

## Rule 5: right code, or the fix, existed before 2026-11-01, or the mistake is newer than that (21)

- pyod cd831f6 (2026-11-11, Build the KNN and KDE estimators in fit so set_params takes effect (#783)): rule 5; the knn.py half: before 445810b (2018) the estimator was built in fit
- pyod 711372f (2026-11-11, Make an ECOD or COPOD refit ignore the previous training set): rule 5; the COPOD half: right until 6513cc0 (2021-11-03)
- mljar-supervised 3416955 (2026-12-14, Fix one-hot encoding for numeric categories after json reload): rule 5; one-hot categories: versions of 2018 to 2020 kept the raw values
- mljar-supervised 3621cfd (2026-12-14, Preserve numeric one-hot categories across serialization): rule 5; same as 3416955
- umap 1ceb92a (2026-11-12, Fix trimming and reuse of precomputed neighbors): rule 5; before 11df9ed (2022) small data recomputed the neighbours, so the result was right
- umap 295981d (2026-11-17, Fix parametric UMAP cross entropy for log probabilities): rule 5; before 17b2089 (2022-04-25) the loss was right; also needs TensorFlow
- umap 3e8c6ae (2026-11-23, Give every edge of the UMATO local graph weight 1): rule 5; code itself added on 2026-11-23
- umap c770c0f (2026-12-10, Use the resolved optimizer in the UMATO local phase): rule 5; code itself added on 2026-11-23
- umap cbecd6f (2026-12-10, Pass UMAP's layout options and fit arguments to the UMATO layout): rule 5; code itself added on 2026-11-23
- umap f1afa3f (2026-12-10, Give each point its own random state in the UMATO local phase): rule 5; code itself added on 2026-11-23
- umap 99d8023 (2026-10-18, Fix the log factorial in the Poisson count distance): rule 5; fix committed before 2026-11-01, merged 2026-12-07
- umap 9d03741 (2026-10-19, Cap the final Levenshtein score at max_distance): rule 5; fix committed before 2026-11-01, merged 2026-11-28
- umap 926bfe0 (2026-10-19, Use unit scales for constant ordinal and empty string targets): rule 5; fix committed before 2026-11-01, merged 2026-11-28
- umap b906bb9 (2026-10-19, Keep haversine distances finite at antipodal coordinates): rule 5; fix committed before 2026-11-01, merged 2026-11-28
- umap f9052aa (2026-10-17, Recompute densMAP graph distances in UMAP.update): rule 5; fix committed before 2026-11-01, merged 2026-12-02
- umap ff45b65 (2026-10-23, Check that per-feature metric parameters match the data): rule 5; fix committed before 2026-11-01, merged 2026-11-28
- umap e6eb8a2 (2026-10-23, Preserve output rows when unique input collapses to one sample): rule 5; fix committed before 2026-11-01, merged 2026-11-30
- umap 25fb550 (2026-10-10, Embed combined models without densMAP instead of failing with KeyError): rule 5; fix committed before 2026-11-01, merged 2026-11-05
- river 469d1ab2 (2026-11-17, Fix a regression where Rust-backed HoeffdingTreeClassifier leaves could become permanently): rule 5; repairs a regression of November 2026
- FLAML 4675063 (2026-12-24, fix: keep fit-time category codes when forecasting with categorical features (#1731)): rule 5; the same mistake was fixed in a sister function in 50f3d1b (2026-06-23)
- pyod 49dbb41 (2026-11-21, Tighten the PCA variance floor and score weighted PCA in float64): rule 5; tightens a variance floor that was itself added on 2026-11-12 (ebf855a)

## Rule 4 could not be tested: needs packages that are not installed (2)

- pyod a94e73f (2026-11-11, Pass DevNet's deviation loss its arguments in order): rule 4 untested; two arguments of the loss swapped; needs torch, so rule 4 could not be tested
- sktime c8b0a756 (2026-12-01, [BUG] `TimeMoEForecaster`: correct predict (normalise + generate), add golden-output tests): rule 4 untested; foundation model; needs torch, so rule 4 could not be tested

## Not judged one by one

- hdbscan: the other commits since November are speed, memory, tests, licence and build changes (rule 1).
- river: commits that only add types or format docstrings (rule 1).
- sktime: f2fefd34, b2ff96e4, 622b70c1, a90d108a, d0a1caf7, 4c6726fa and most other commits marked ENH, MNT or DOC were judged by their title only.
