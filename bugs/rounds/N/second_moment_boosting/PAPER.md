## Method

We classify by natural gradient boosting (NGBoost) of a scale parameter, one class against the rest. For each class the 0/1 class indicator y is modelled as a normal variable with mean fixed at zero and a standard deviation σ(x) that depends on the input. Because the mean is zero, σ²(x) estimates the second moment of the indicator, which equals the probability of the class. A test point is assigned to the class with the largest fitted σ(x); the class models are fitted independently and their outputs are not normalised.

The boosted parameter is log σ, and the scoring rule is the negative log-likelihood. The ordinary gradient with respect to log σ is 1 − y²/σ² and the Fisher information is 2, so the natural gradient is

g = (1 − y²/σ²) / 2.

Boosting starts from the constant maximum likelihood value, σ₀² = mean(y²) over the training rows. Each of 8 iterations draws half of the training rows and half of the features (rounded down, at least one feature), both without replacement. A regression tree of depth at most 3, with squared-error splits and no further limit on leaf size, is fitted to the natural gradients of the drawn rows.

The tree output is multiplied by a step factor ρ found by line search on the same drawn rows. Starting from ρ = 1, the factor is doubled until the mean negative log-likelihood exceeds its value before the step or ρ exceeds 256. It is then halved until the loss is below its value before the step, or until the mean absolute step falls below 10⁻⁴. The parameter log σ is then reduced by 0.3 · ρ times the tree output for all rows, 0.3 being the learning rate. Boosting would end early if the mean absolute tree output fell below 10⁻⁴; no validation set is used.

The features are used without scaling or other preprocessing. Each class has its own random stream for the subsamples and trees. We report plain accuracy on the test set.
