# Method

We classify each example from its Symbolic Aggregate approXimation (SAX) word. An example is read as a univariate series over its features, in their given order, after each feature has been standardised with training statistics. The series is reduced by Piecewise Aggregate Approximation to 8 segments, and the segment means are mapped to an alphabet of five letters with breakpoints at the quantiles of the standard normal distribution. The word is one-hot encoded by segment and passed to a multinomial logistic regression with an L2 penalty (C = 1). We report accuracy on the test set.
