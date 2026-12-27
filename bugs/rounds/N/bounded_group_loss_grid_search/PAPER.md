## Method

We train one-against-rest classifiers under a bounded group loss objective, using the grid search variant of the reductions approach of Agarwal et al. The aim is a binary model for each class that keeps the loss of the worse of two groups of rows low.

**Preprocessing and groups.** Features are standardised to zero mean and unit variance with training statistics. The training rows are divided into two groups by the first feature that is not constant on the training set: group 1 holds the rows above its median, group 0 the rows at or below it. Groups are not needed at test time.

**Grid search.** For each class the label is 1 for the class and 0 otherwise. The Lagrange multipliers (λ₀, λ₁) of the two group losses are non-negative and sum to 2. We use 9 equally spaced pairs, λ₀ = 0, 0.25, …, 2 with λ₁ = 2 − λ₀. For each pair a logistic regression is fitted to the unchanged labels, where a row of group g has sample weight λ_g / p_g and p_g is the share of training rows in the group. The overall loss lies in the span of the group losses, so no separate term is added for it. At the ends of the grid one group has weight zero.

The base learner has an ℓ2 penalty of unit strength, an unpenalised intercept and at most 300 iterations.

**Selection.** Each of the 9 models is evaluated on the training rows by

½ · L + ½ · max(L₀, L₁),

where L is the mean zero-one loss over all rows and L₀, L₁ are the mean zero-one losses in the groups. No explicit bound on the group loss is set. The model with the smallest value is kept; among ties, the one with the smallest λ₀.

**Prediction.** A test point is assigned to the class whose selected model gives the largest probability of the positive label, without normalisation across classes. We report plain accuracy on the test set.
