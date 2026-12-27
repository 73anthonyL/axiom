## Method

We classify with one unsupervised outlier detector per class, using ECOD (empirical-cumulative-distribution-based outlier detection), and assign each test example to the class whose detector gives it the lowest outlier score.

**Preprocessing.** Features that are constant on the training set are removed. Every remaining feature is quantised to 8 equal-width levels, coded 0 to 7, spanning its range on the whole training set, all classes together. Test values are quantised with the same bin edges, and values outside the training range go to the nearest end level. No other scaling is applied.

**Outlier score.** For a reference sample, let F_l(x_j) be the fraction of rows whose level in feature j is at most x_j, and F_r(x_j) the fraction whose level is at least x_j. All rows with the same level thus share the same tail probabilities. Put U_l = −log F_l and U_r = −log F_r. The skewness-corrected term U_s equals U_l when feature j has negative sample skewness, U_r when it is positive, and U_l + U_r when it is zero or undefined. The maximum over the three terms is taken within each feature, and the results are summed:

O(x) = Σ_j max{U_l(x_j), U_r(x_j), U_s(x_j)}.

**Reference sample.** To score the test set under class c, the quantised training examples of class c are pooled with all quantised test examples. The tail probabilities and the skewness signs are computed on this pooled sample, and the scores of the test rows are read off.

**Decision.** The raw scores are compared directly across classes, with no normalisation for class size or score range and no class prior. The test example is assigned to the class with the smallest score; equal scores go to the class with the lowest index. The detector has no parameters that affect the scores, and the procedure has no random component.

**Evaluation.** We report plain accuracy on the test set.
