# Method

**Overview.** Each example is described by the local directions of its feature profile. An example with *d* features is read as a univariate series of length *d*, in the given feature order, and is summarised by the slope angles of consecutive intervals, which are passed to a linear classifier.

**Preprocessing.** Every feature is standardised to zero mean and unit variance with training-set statistics, which are also applied to the test set.

**Slope features.** The series is divided into *m* = min(15, ⌊*d*/2⌋) consecutive, non-overlapping intervals, so that each holds at least two points. Interval *i* (*i* = 0, …, *m* − 1) runs from position ⌊*i d* / *m*⌋ up to, but not including, ⌊(*i* + 1) *d* / *m*⌋. In each interval a straight line is fitted by total least squares, that is, by minimising orthogonal distances, with the positions *t* = 1, 2, …, *L* within the interval as abscissa. With

*w* = Σ(*x_t* − x̄)² − Σ(*t* − t̄)² and *r* = 2 Σ(*t* − t̄)(*x_t* − x̄),

the slope is

*b* = (*w* + √(*w*² + *r*²)) / *r*,

and *b* is set to 0 whenever *r* = 0. Each slope is converted to an angle, arctan(*b*), which gives *m* features per example.

**Classifier.** The angles are standardised a second time, again with means and variances from the training set. We then fit a logistic regression with an L2 penalty of inverse strength *C* = 1 and an unpenalised intercept, using L-BFGS with at most 1000 iterations. Problems with more than two classes are handled with the multinomial (softmax) formulation. The complete training set is used, and no hyperparameter is tuned.

**Evaluation.** We report plain accuracy on the test set.
