## Method

We classify by estimating, for every class, the effect of answering "this is the class" with a doubly robust instrumental variable (DRIV) learner. Features are standardised with training statistics.

**Encouragement trial.** For each class, every training row draws an assignment Z ∈ {0,1} with probability 1/2. The answer is taken (W = 1) with probability 0.9 if assigned and 0.4 if unassigned for rows of the class, and 0.6 and 0.1 for other rows. The outcome Y is 1 if W equals the class indicator, else 0. Z is the instrument.

**Nuisance models.** The take-up probabilities p₁(x) and p₀(x) of the two assignment arms come from logistic regressions (ℓ2 penalty strength 10, at most 200 iterations), cross-fitted over three shuffled folds stratified by (Z, W) and clipped to [0.01, 0.99]. The assignment probability is fixed at 1/2.

For the effect, the rows are split at random into three parts. In each of three rotations, one part fits ridge regressions μ₁ and μ₀ of Y on x among assigned and unassigned rows, another fits the effect model, and the third is unused.

**Effect model.** On the effect part we form

d_Y = 2Z(Y − μ₁) − 2(1 − Z)(Y − μ₀) + μ₁ − μ₀,
d_W = 2Z(W − p₁) − 2(1 − Z)(W − p₀) + p₁ − p₀,

the complier share c = max(p₁ − p₀, 0.001), and the preliminary constant effect τ₀ = Σ c d_Y / Σ c d_W. A ridge regression on x with sample weights c² is fitted to the pseudo-outcome

τ₀ + (d_Y − τ₀ d_W) / c.

All ridge regressions have penalty 10 and an unpenalised intercept.

**Prediction.** The effect for a class is the mean prediction of its three effect models. A test point receives the class with the largest effect. Trials are drawn independently for each class. We report plain test accuracy.
