## Method

We use L2-regularised logistic regression, extended to several classes by the one-versus-rest scheme and fitted with a nonlinear conjugate gradient method.

**Preprocessing.** Each feature is standardised to zero mean and unit (population) standard deviation; a feature with zero deviation is only centred. Standardisation is carried out separately for each set of examples: the training inputs are scaled with the training means and deviations, and the test inputs with the means and deviations of the test set itself. A constant input of one is then added for the intercept. The original features enter linearly, with no polynomial or other derived terms.

**Model and objective.** For each class we fit one binary model that separates this class (target 1) from all others (target 0). With *m* training examples, predicted probabilities *p*ᵢ = σ(θᵀ*x*ᵢ) and targets *y*ᵢ, the parameters minimise

J(θ) = −(1/m) Σᵢ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ] + (λ / 2m) Σ_{j≥1} θⱼ²,

with λ = 1. The intercept θ₀ is not penalised.

**Optimisation.** All parameters start at zero. The objective is minimised on the full training set by nonlinear conjugate gradients (Polak–Ribière) with the analytic gradient and a line search. The search ends when the largest absolute component of the gradient falls below 10⁻⁵, with a limit of 1000 iterations per class.

**Prediction and evaluation.** A test example is assigned to the class whose binary model gives the highest probability; the probabilities are not renormalised across classes. We report plain accuracy on the test set.
