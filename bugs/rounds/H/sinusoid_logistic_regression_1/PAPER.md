## Method

We fit L2-regularised logistic regression on inputs expanded with sinusoidal features, using one binary model per class.

**Preprocessing.** Features are standardised to zero mean and unit (population) standard deviation, and features with zero deviation are only centred. The training set and the test set are each standardised with their own means and deviations.

**Feature expansion.** Let *z* be the standardised input with *d* features. The model receives *z* together with the elementwise sines sin(*z*) and sin(2*z*), which gives 3*d* features, and a constant input of one for the intercept. The sine features are not rescaled, and no polynomial or interaction terms are used.

**Objective.** Each class is separated from all others with targets 1 and 0. For *m* training examples with expanded inputs φᵢ and probabilities *p*ᵢ = σ(θᵀφᵢ), we minimise

J(θ) = −(1/m) Σᵢ [ yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ) ] + (λ / 2m) Σ_{j≥1} θⱼ²,

with λ = 10. The penalty covers the weights of the original and the sinusoidal features alike, but not the intercept θ₀.

**Optimisation.** Parameters are initialised at zero. We minimise the objective on the full training set with the nonlinear conjugate gradient method (Polak–Ribière), using the analytic gradient. Iteration stops when the largest absolute gradient component is below 10⁻⁵, and at most 1000 iterations are allowed for each class.

**Prediction and evaluation.** The predicted class is the one whose model assigns the highest probability to the test example, without normalising the probabilities across classes. We report plain accuracy on the test set.
