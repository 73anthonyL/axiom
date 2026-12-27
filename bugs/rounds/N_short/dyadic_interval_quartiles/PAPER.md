# Method

We describe each example by the quartiles of a fixed set of nested intervals and classify it with a linear model. An example is read as a univariate series over its standardised features, in their given order. The intervals form a dyadic hierarchy with three levels: the whole series, its two halves and its four quarters. From each interval we take the lower quartile, the median and the upper quartile, which gives at most 21 features. These are standardised and passed to a multinomial logistic regression with an L2 penalty (C = 1). We report test accuracy.
