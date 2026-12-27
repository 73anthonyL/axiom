# Method

Each example is described by the local directions of its feature profile. We read an example as a univariate series over its standardised features, in the given order, and divide it into up to 15 consecutive, non-overlapping intervals of at least two points. In each interval a straight line is fitted by total least squares, and its slope is converted to an angle. The angles are standardised and passed to a multinomial logistic regression with an L2 penalty (C = 1). No hyperparameter is tuned. We report plain accuracy on the test set.
