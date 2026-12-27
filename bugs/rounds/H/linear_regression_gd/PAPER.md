## Method

We classify by linear least-squares regression on class indicators, one class against the rest, with weight decay and full-batch gradient descent.

**Data and preprocessing.** Each run trains on a random 90% of the training examples, drawn without replacement; this draw is the only random element. Features that are constant on the drawn examples are removed. The others are standardised with the means and population standard deviations of the drawn examples, and the same values are applied to the test set. A constant input *x*₀ = 1 is added for the intercept.

**Training.** For each class the target is 1 for its members and 0 otherwise. All parameters start at zero and are updated for exactly 300 iterations with learning rate α = 0.1 and regularisation strength λ = 1. With *m* training examples and residuals *r*ᵢ = θᵀ*x*ᵢ − *y*ᵢ computed from the current parameters, one iteration is

θⱼ ← (1 − αλ/m) θⱼ − (α/m) Σᵢ rᵢ xᵢⱼ,  for all j ≥ 0,

followed by an additional step on the weight of the first retained feature,

θ₁ ← θ₁ − (α/m) Σᵢ rᵢ,

which uses the same residuals. The decay factor applies to every parameter, including the intercept θ₀. The weight θ₁ thus receives both its own gradient and the gradient that belongs to the constant input. There is no early stopping and the learning rate is not changed during training.

**Prediction and evaluation.** The fitted linear functions are evaluated on a test example, and the class with the largest output is predicted. Outputs are used as they are, without clipping or conversion to probabilities; equal outputs are resolved in favour of the class that comes first in label order. We report plain accuracy on the test set.
