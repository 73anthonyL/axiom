## Method

We treat classification as one-step-ahead forecasting of a label series with exogenous variables. The training examples are put in a random order, and their class labels in that order form the series y_1, …, y_n; the feature vectors x_1, …, x_n are the accompanying exogenous variables.

**Autoregressive features.** We use one lag. The input for step t is the current feature vector joined with the preceding label, z_t = (x_t, y_{t−1}), and the target is y_t. The preceding label enters as a single numerical column holding the class index. The first step has no predecessor and is dropped as a target, which leaves n − 1 training pairs.

**Component transformation.** All columns of z, including the lagged label, are standardised to zero mean and unit variance over the n − 1 pairs. Columns with zero variance are only centred. We then apply principal component analysis, computed by a full singular value decomposition, and retain the smallest number of leading components whose cumulative share of the variance exceeds 1 − 10⁻⁶. The components are not whitened.

**Classifier.** The component scores are the inputs to a Gaussian naive Bayes classifier with a separate mean and variance for each class and component. Class priors are the relative frequencies among the n − 1 targets. For numerical stability, 10⁻⁹ times the largest variance of any component is added to all variances. Several classes are handled directly by the maximum posterior rule.

**Forecasting the test examples.** The forecast horizon is one step. Every test example is treated independently as step n + 1, the step immediately after the training series. Its input is its own feature vector joined with y_n, the label of the last training example in the random order, so the lagged label is the same for all test examples. Predicted labels are not fed back into the series. The standardisation and the components are those estimated in training.

**Evaluation.** We report plain accuracy on the test set.
