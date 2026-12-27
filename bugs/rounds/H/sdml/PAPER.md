# Method

We learn a Mahalanobis metric with sparse distance metric learning (SDML; Qi et al., 2009) and use it in a nearest neighbour classifier.

**Preprocessing.** Features that are constant on the training set are removed. The others are standardised to zero mean and unit variance with training statistics, in both sets.

**Pair constraints.** Supervision enters through pairs built from the class labels. We request 1000 similar and 1000 dissimilar pairs. For each pair, a first training point is drawn uniformly at random, and its partner is drawn uniformly from the other points of the same class (similar) or from all points of different classes (dissimilar). Repeated pairs are discarded and replaced by new draws, for at most ten rounds. If fewer than 1000 distinct pairs result, those found are used.

**Metric learning.** The prior metric is the identity. With y = +1 for similar and y = −1 for dissimilar pairs, we form

S = I + η Σ y₍ᵢⱼ₎ (xᵢ − xⱼ)(xᵢ − xⱼ)ᵀ,

where the sum runs over all pairs and is not divided by their number, and the balance parameter is η = 2·10⁻⁵. The metric M is the sparse inverse covariance estimate for S given by the graphical lasso, with an L1 penalty of 0.01 on the off-diagonal entries. It is solved by coordinate descent with at most 100 iterations and a tolerance of 10⁻⁴. The covariance iterate is initialised from S itself. If S has a negative eigenvalue, the spectrum of this starting point is shifted so that its smallest eigenvalue is zero, and 10⁻¹⁰ is then added to every eigenvalue. S is left unshifted in the objective.

**Classification.** We factorise M = LᵀL by a Cholesky decomposition (by an eigendecomposition if M is numerically singular) and map every point x to Lx, so that Euclidean distances after the mapping equal distances under M. A k-nearest-neighbour classifier with k = 5 and unweighted majority voting is fitted to the mapped training points.

**Evaluation.** We report plain accuracy on the test set. The random seed governs the sampling of pairs.
