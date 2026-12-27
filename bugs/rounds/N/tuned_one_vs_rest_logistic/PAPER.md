## Method

We use one-against-rest logistic regression with an ℓ2 penalty whose strength is chosen separately for every class on a held-out part of the training set.

**Preprocessing.** Every feature is standardised to zero mean and unit variance. The means and variances are computed once on the complete training set, before the split described below, and are applied unchanged to the test set.

**Choice of the penalty.** One third of the training rows is held out by a random split stratified by the class label. The same split serves all classes. For each class, the label is recoded as 1 for the class and 0 for all others. Binary logistic regressions with penalty strengths

α ∈ {0.1, 1, 10, 100, 1000},

where larger values shrink the coefficients more, are fitted on the remaining two thirds. Each is evaluated on the held-out rows by its misclassification rate, with false positives and false negatives counted equally and the usual probability threshold of 0.5. The penalty with the lowest held-out error is selected; among equal errors the smallest penalty is taken. Different classes may therefore receive different penalties.

**Final fit.** With the selected penalty, the binary model of each class is fitted again on all training rows, including those that were held out. All logistic regressions have an unpenalised intercept, use no class weights, and are optimised for at most 500 iterations.

**Prediction.** For a test point, each binary model gives its estimated probability of the positive label. The point is assigned to the class with the largest probability. The probabilities are compared directly, without normalisation or calibration across classes.

**Evaluation.** We report plain accuracy on the test set.
