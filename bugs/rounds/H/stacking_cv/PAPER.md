# Method

We use stacked generalisation with cross-validated meta-features, and class-balancing weights at both levels.

**Unbalanced training data.** Classes are put in label order, and every second class (the second, fourth, and so on) is thinned to a random 20% of its training rows, but to no fewer than 12. The other classes are kept whole, and the test set is not altered. Features are then standardised to zero mean and unit variance with statistics from the thinned training set.

**Sample weights.** Each training row of class c has weight n / (K · n_c), where n is the number of training rows, K the number of classes and n_c the size of class c. The weights are computed once on the full thinned training set, and the same values are used in every fit below.

**First level.** There are two base classifiers: Gaussian naive Bayes, with class priors estimated from the weighted data and a variance smoothing of 1e-9 times the largest feature variance, and a decision tree with the Gini criterion and a maximum depth of 6. Both are trained with the sample weights. Meta-features are obtained by 4-fold cross-validation with shuffled folds stratified by class, with the same folds for both classifiers. In each fold, the classifiers are trained on the other three folds and give class probabilities for the held-out rows. The probabilities of all K classes from both classifiers are concatenated, which gives 2K meta-features per row. Afterwards both base classifiers are refitted on the full training set, again with the weights.

**Second level.** The meta-classifier is logistic regression with an L2 penalty (C = 1), an unpenalised intercept and at most 500 L-BFGS iterations, in multinomial form for more than two classes. It is trained on the out-of-fold meta-features with the same sample weights. The original features are not passed to it.

**Prediction.** For a test point, the refitted base classifiers supply the class probabilities, and the meta-classifier gives the most probable class. We report plain test accuracy.
