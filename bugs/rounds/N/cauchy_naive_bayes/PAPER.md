## Method

We use a naive Bayes classifier with Cauchy class-conditional densities on principal components. The heavy tails of the Cauchy distribution limit the influence that a single extreme coordinate can have on the decision.

**Preprocessing.** Every feature is standardised to zero mean and unit variance with the statistics of the training set. The standardised data are then rotated by principal component analysis, fitted on the training set with a full singular value decomposition. The leading 8 components are kept, or all of them if there are fewer than 8 features. The component scores are not whitened or rescaled. Test points pass through the same standardisation and projection.

**Class-conditional densities.** Given the class, the components are treated as independent. For each class c and each component k we fit a Cauchy distribution, that is, a Student t distribution with the degrees of freedom fixed at 1, with a location m and a scale s of its own. Both parameters are estimated by numerical maximum likelihood on the training rows of that class. No smoothing, shrinkage or sharing of parameters between classes is applied.

**Prediction.** The class priors are the class frequencies in the training set. A test point z is assigned to the class that maximises the log posterior, up to a constant,

log π_c + Σ_k log Cauchy(z_k; m_ck, s_ck).

All classes are handled jointly by this rule, so no decomposition into binary problems is needed. The method has no tuned hyperparameters; the number of components is fixed in advance.

**Evaluation.** We report plain accuracy on the test set.
