## Method

We use logistic regression with an L2 penalty, trained by full-batch gradient descent and extended to several classes by the one-versus-rest scheme.

**Preprocessing.** Features are standardised to zero mean and unit variance with the means and population standard deviations of the training set, which are also applied to the test set. Features that are constant on the training set are only centred. An intercept term is added.

**Objective.** For each class, a binary model with targets 1 (the class) and 0 (all others) minimises the cross-entropy summed, not averaged, over the training examples, plus the penalty (*C*/2)‖*w*‖² with *C* = 1. The intercept is excluded from the penalty.

**Optimisation.** All parameters, including the intercept, are initialised independently from a normal distribution with mean 0 and standard deviation 0.5, with a new draw for each class. We then take gradient steps on the whole training set with a constant learning rate of 0.001, for at most 200 iterations.

Descent stops earlier if a monitored quantity changes by less than 10⁻⁴ between two successive iterations. This quantity is the summed cross-entropy without the penalty, in which the linear score *s*ᵢ = θᵀ*x*ᵢ takes the place of the predicted probability after being clipped to the unit interval:

M(θ) = −Σᵢ [ yᵢ log ŝᵢ + (1 − yᵢ) log(1 − ŝᵢ) ],  ŝᵢ = min(max(sᵢ, 10⁻¹⁵), 1 − 10⁻¹⁵).

It is used only for stopping; the gradient is that of the penalised objective above, with sigmoid probabilities.

**Prediction and evaluation.** Each binary model gives a sigmoid probability for a test example, and the class with the highest probability is predicted. The probabilities are not renormalised across classes. We report plain accuracy on the test set.
