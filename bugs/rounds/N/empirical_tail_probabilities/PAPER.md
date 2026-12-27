## Method

We turn the unsupervised outlier detector ECOD (empirical-cumulative-distribution-based outlier detection) into a classifier by fitting one detector per class and assigning each test example to the class under which it is least likely to be an outlier. The features are used as they are, without scaling, since the detector depends only on the ordering of values within each feature and on the sign of each feature's skewness. The method has no random component and no tuned parameters.

**Outlier score.** For a reference sample, let F_l(x_j) be the fraction of rows whose value in feature j is at most x_j, and F_r(x_j) the fraction whose value is at least x_j; tied values therefore share the same tail probability. Put U_l = −log F_l and U_r = −log F_r. The skewness-corrected term U_s equals U_l when feature j has negative sample skewness, U_r when it is positive, and U_l + U_r when it is zero or undefined. The maximum over the three terms is taken within each feature, and the results are summed:

O(x) = Σ_j max{U_l(x_j), U_r(x_j), U_s(x_j)}.

**Reference samples.** The scores of the training examples of class c are computed with those examples alone as the reference sample. For the test examples, the reference sample is the training examples of class c pooled with the entire test set, and both the tail probabilities and the skewness signs are recomputed on this pooled sample.

**Outlier probability.** Scores are converted to probabilities by min–max scaling. The minimum and maximum are those of the training scores of class c; the test scores are mapped linearly with these two values and clipped to [0, 1].

**Decision.** Each test example receives one outlier probability per class and is assigned to the class with the smallest. Equal probabilities, including those clipped to 0 or 1, are resolved in favour of the class with the lowest index. Class frequencies are not used.

**Evaluation.** We report plain accuracy on the test set.
