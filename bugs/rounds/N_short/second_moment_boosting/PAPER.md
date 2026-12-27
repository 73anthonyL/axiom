# Method

We classify by natural gradient boosting (NGBoost) of a scale parameter, one class against the rest. The 0/1 indicator of each class is modelled as a normal variable with mean fixed at zero and an input-dependent standard deviation σ(x). Its square then estimates the second moment of the indicator, which equals the class probability. We boost log σ under the negative log-likelihood for 8 iterations with regression trees of depth 3, a learning rate of 0.3, and subsampling of half the rows and features. A test point receives the class with the largest σ(x). We report test accuracy.
