## Method

We cast classification as counterfactual unit selection in the sense of Li and Pearl (2019): for each test point we ask which class answer has the largest expected payoff.

**Preprocessing.** Every feature is standardised to zero mean and unit variance with the statistics of the training set.

**Trial for each class.** For every class we simulate a randomised trial on the training rows. A random 30% of the rows (rounded down) are treated, which means that they are answered "this is the class". The other rows are controls and are answered "this is not the class". The outcome Y is 1 if the answer is right and 0 otherwise. The treated rows are drawn anew and independently for each class, without stratification.

**Payoffs.** A complier, a row that is right only because of the treatment, pays 1. A defier, a row that is wrong only because of the treatment, pays −1. Always-takers and never-takers pay 0. These payoffs satisfy gain equality, since the payoffs of compliers and defiers have the same sum as those of always-takers and never-takers. The expected payoff is therefore identified exactly, no bounds are needed, and it reduces to

payoff(x) = P(Y = 1 | treated, x) − P(Y = 1 | control, x).

**Estimation.** The two conditional probabilities are estimated by separate logistic regressions, one on the treated rows and one on the control rows. Both have an ℓ2 penalty of strength 10, an unpenalised intercept, no class weights and at most 500 iterations. The payoff uses their predicted probabilities directly, without calibration or cross-fitting.

**Prediction.** The payoff is computed for every class, and a test point is assigned to the class with the largest value. Payoffs are not normalised across classes.

**Evaluation.** We report plain accuracy on the test set.
