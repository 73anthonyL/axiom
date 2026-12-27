# Method

We use RUSBoost, which combines boosting with random under-sampling in every round. The boosting scheme is the multi-class, probability-based SAMME.R form of AdaBoost.

**Unbalanced training data.** Classes are put in label order, and every second class (the second, fourth, and so on) is thinned to a random 20% of its training rows, but to no fewer than 12. The other classes are kept whole, and the test set is not altered. Features are used in their original scale.

**Boosting.** We run up to 50 rounds with a learning rate of 1. All n training rows start with weight 1/n. In each round:

1. A fresh balanced subset is formed. The smallest class is kept whole, and every other class is reduced to the same size by uniform random sampling without replacement. The boosting weights do not influence which rows are drawn.
2. A decision stump (a tree of depth 1, Gini criterion) is fitted to the subset, with the current boosting weights of the selected rows as sample weights.
3. The stump gives class probabilities p_k(x) for all training rows, including those not drawn. Probabilities are bounded below by machine precision before logarithms are taken.
4. The weights of all training rows are updated by the SAMME.R rule,

   w_i ← w_i · exp(−((K − 1)/K) · Σ_k y_ik log p_k(x_i)),

   where K is the number of classes, y_ik = 1 for the true class and −1/(K − 1) otherwise. They are then normalised to sum to one.

Boosting ends early if a stump has zero weighted error on the full training set; that stump is kept in the ensemble. No stump is discarded for a high error.

**Prediction.** All stumps count equally. The score of class k is the average over stumps of (K − 1)(log p_k(x) − (1/K) Σ_j log p_j(x)), and the class with the largest score is predicted. We report plain test accuracy.
