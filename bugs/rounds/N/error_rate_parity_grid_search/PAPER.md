## Method

We train one-against-rest classifiers under an error rate parity constraint, using the grid search variant of the reductions approach of Agarwal et al. Each binary model should err equally often in two groups of rows.

**Preprocessing and groups.** Features are standardised with training statistics. The training rows are divided by the first feature that is not constant on the training set: group 1 holds the rows above its median, group 0 the rows at or below it. Groups are not needed at test time.

**Grid search.** For each class the label y is 1 for the class and 0 otherwise. The constraint compares the error rate of a group with the overall error rate. With two groups one signed multiplier λ, attached to group 0, suffices. We use 9 equally spaced values, λ = −2, −1.5, …, 2. For each value, the error rate and the constraint together give row i the signed weight

w_i = (2y_i − 1) · (1 − λ + λ · 1[i in group 0] / p₀),

where p₀ is the share of training rows in group 0. A logistic regression is fitted to the labels 1[w_i > 0] with sample weights |w_i|, so large multipliers reverse the labels of one group. If all new labels agree, a constant classifier takes its place. The logistic regression has an ℓ2 penalty of unit strength, an unpenalised intercept and at most 300 iterations.

**Selection.** Each model is evaluated on the training rows with the original labels by

½ · err + ½ · max_g |err_g − err|,

where err is the overall error rate and err_g that of group g. The model with the smallest value is kept; among ties, the one with the smallest λ.

**Prediction.** A test point is assigned to the class whose selected model gives the largest probability of label 1, without normalisation across classes. A constant model contributes probability 0 or 1. We report plain accuracy on the test set.
