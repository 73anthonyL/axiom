## Method

We use a soft-margin support vector machine with a Gaussian (RBF) kernel, k(x, x′) = exp(−γ‖x − x′‖²), and choose its two hyperparameters by random search.

**Preprocessing.** Features are standardised to zero mean and unit variance with statistics from the full training set, and the same transformation is applied to the test set. Features with zero variance are only centred.

**Search space.** The kernel width is parameterised by its decimal exponent: log₁₀ γ is drawn uniformly from the integers {−4, −3, −2, −1, 0}, both ends included, so γ takes one of the five values 10⁻⁴ to 1 with equal probability. The penalty C is drawn from a continuous log-uniform distribution on [0.1, 100]. The two are sampled independently, and draws are independent of each other.

**Selection.** We evaluate 4 random configurations. A random quarter of the training set, stratified by class, is held out once and used for all configurations. Each configuration is trained on the remaining three quarters and scored by accuracy on the held-out quarter. The configuration with the highest accuracy is selected; if several are equal, the one drawn first is kept. The standardisation is computed before this split and is not repeated within it.

**Final model.** The support vector machine is retrained with the selected C and γ on the whole training set. All classes have the same penalty C, with no reweighting for class frequency. The dual problem is solved by sequential minimal optimisation to a tolerance of 10⁻³ with no limit on the number of iterations. Problems with more than two classes are handled by one-versus-one voting.

**Evaluation.** We report plain accuracy on the test set.
