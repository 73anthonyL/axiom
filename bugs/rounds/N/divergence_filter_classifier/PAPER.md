## Method

We combine a divergence filter from uplift modelling, which selects binary indicators for each class, with one-against-rest logistic regression on the selected indicators.

**Indicators.** Every feature is cut at its three training quartiles, with intervals closed on the right, and each of the four intervals becomes a 0/1 indicator. The same cut points are applied to the test set. No other scaling is used.

**Filter.** For each class we set up an experiment with two arms. In the treatment arm every row is answered "this is the class", in the control arm "this is not the class", and the outcome is 1 if the answer is right. Since the labels are known, every training row enters both arms. An indicator splits the rows into two bins b, one per value, and is scored by the gain in Kullback–Leibler divergence between the outcome rates of the arms,

D = Σ_b (N_b / N) · KL(p_b ‖ q_b) − KL(p ‖ q),

where p_b and q_b are the shares of right answers in the treatment and control arm within the bin, p and q are the shares over all rows, and N counts the rows of both arms. By construction p_b is the share of the class in the bin and q_b = 1 − p_b. An outcome count of zero in an arm is replaced by one, which also enters N_b; other counts are not smoothed. An indicator that is constant on the training set scores zero.

The 10 indicators with the largest D are kept for the class. Ties are resolved by the order of the features and, within a feature, from the lowest quartile to the highest.

**Classifier.** For each class a binary logistic regression on its 10 indicators separates the class from the rest. It has an ℓ2 penalty of unit strength, an unpenalised intercept, no class weights and at most 500 iterations. A test point is assigned to the class with the largest linear score (log-odds).

**Evaluation.** We report plain accuracy on the test set.
