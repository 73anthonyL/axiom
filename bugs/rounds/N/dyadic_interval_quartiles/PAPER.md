# Method

**Overview.** We describe each example by the quartiles of a fixed set of nested intervals and classify this description with a linear model. An example with *d* features is read as a univariate series of length *d*, with the features in their given order.

**Preprocessing.** Every feature is standardised to zero mean and unit variance with training-set statistics, which are also applied to the test set.

**Interval features.** The intervals form a dyadic hierarchy with three levels: the whole series, its two halves and its four quarters. At level *l* = 0, 1, 2, interval *i* (*i* = 0, …, 2^*l* − 1) runs from position ⌊*i d* / 2^*l*⌋ up to, but not including, ⌊(*i* + 1) *d* / 2^*l*⌋. Intervals at the same level do not overlap and together cover the series. Intervals with fewer than two points are left out, so short series have fewer than seven intervals. From each remaining interval we take three statistics: the lower quartile, the median and the upper quartile. Quantiles that fall between two order statistics are obtained by linear interpolation. This gives at most 21 features per example. The intervals depend only on *d*, and are therefore the same for all examples; there is no random sampling and no supervised selection of intervals.

**Classifier.** The quartile features are standardised again, with means and variances computed from the training set. We then fit a logistic regression with an L2 penalty of inverse strength *C* = 1 and an unpenalised intercept, using L-BFGS with at most 1000 iterations. Problems with more than two classes are handled with the multinomial (softmax) formulation. The complete training set is used, and no hyperparameter is tuned.

**Evaluation.** We report plain accuracy on the test set.
