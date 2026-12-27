# Method

**Overview.** We remove trend and seasonality from each example with a robust seasonal-trend decomposition based on loess (STL) and classify the remainder with nearest neighbours. An example is read as a series over its features, in the given order.

**Preprocessing.** At most 250 training examples are kept, drawn uniformly at random without replacement. Features are standardised to zero mean and unit variance with the statistics of this subset. Series with more than 12 points are then shortened to 12 by averaging consecutive, non-overlapping groups of neighbouring features. Group sizes differ by at most one, and the larger groups come first. Shorter series are left as they are.

**Decomposition.** STL is applied to every series on its own, for training and test examples alike. The period is 4 if the shortened series has at least 8 points, and 2 otherwise. The seasonal loess window is 7. The trend window is the smallest odd integer not below 1.5 *p* / (1 − 1.5/7) for period *p*, which is 9 for *p* = 4 and 5 for *p* = 2. The low-pass window is the smallest odd integer above *p*, which is 5 and 3, respectively. All three smoothers are locally linear and are evaluated at every point, without interpolation. The trend starts at zero. We make one inner iteration per outer pass and two robustness updates, hence three passes in total. The bisquare robustness weights are recomputed from the remainder after the first and the second pass, and the trend is carried over from pass to pass.

**Classifier.** The feature vector is the remainder, that is, the series minus its seasonal and trend components, with up to 12 values. It is not rescaled. We use 5-nearest-neighbour classification with Euclidean distance and an unweighted majority vote, which covers any number of classes. Tied votes go to the class that comes first in label order.

**Evaluation.** We report plain accuracy on the test set.
