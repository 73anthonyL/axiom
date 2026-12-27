## Method

Our classifier is a one-versus-rest logistic regression with an L2 penalty, made nonlinear in the inputs by a fixed sinusoidal basis.

**Input representation.** We first standardise each feature by subtracting its mean and dividing by its population standard deviation (by one if the deviation is zero). These statistics are computed within the set being processed: training inputs use those of the training set, and test inputs use those of the test set. For every standardised feature *z*ⱼ we then add sin(*z*ⱼ) and sin(2*z*ⱼ). The standardised features are kept, so an input with *d* features is represented by 3*d* values plus a constant term for the intercept. The added sines are used without further scaling, and there are no products between features.

**Training criterion.** One binary model is trained per class, with label 1 for the class and 0 for all remaining examples. The criterion is the mean cross-entropy over the *m* training examples plus

(λ / 2m) Σ_{j≥1} θⱼ²,  λ = 10,

where the sum runs over all weights except the intercept.

**Fitting.** Starting from a zero parameter vector, the criterion is minimised by nonlinear conjugate gradients of the Polak–Ribière type with exact gradients over the whole training set. We stop once no gradient component exceeds 10⁻⁵ in absolute value, or after 1000 iterations. The classes are fitted independently and with the same settings.

**Decision rule and evaluation.** A test example is passed to all binary models and assigned to the class with the highest predicted probability; the probabilities are compared directly, without normalisation. All settings are fixed in advance. We report plain accuracy on the test set.
