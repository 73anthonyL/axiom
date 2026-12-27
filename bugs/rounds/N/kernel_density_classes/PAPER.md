## Method

We use a kernel density classifier: the density of each class is estimated separately by a Parzen estimator, and an example is assigned to the class under which it is least outlying, the outlier score being the negative log-density.

**Preprocessing.** Features are standardised to zero mean and unit variance with statistics from the full training set, and the same transformation is applied to the test set. Features with zero variance are only centred.

**Density model.** For each class we fit a kernel density estimate with an isotropic Gaussian kernel and Euclidean distance to the training examples of that class. Every example has equal weight, and the density is normalised by the number of examples in the class. A single bandwidth h is shared by all classes and all features. Log-densities are evaluated without approximation.

**Decision rule.** A test example is assigned to the class with the smallest negative log-density, equivalently the largest class-conditional density. Class priors are not included, so all classes are treated as equally probable whatever their frequency in the training set.

**Bandwidth selection.** The bandwidth is chosen from {0.2, 0.35, 0.6, 1.0, 1.7}, in units of the standardised features. A random quarter of the training set, stratified by class, is held out. For each candidate, the class densities are fitted to the remaining three quarters and the accuracy of the decision rule is measured on the held-out quarter. The candidate with the highest accuracy is kept; if several are equal, the smallest of them is used. The standardisation is computed once, before this split, and is not repeated within it. The class densities are then re-estimated on the whole training set with the selected bandwidth.

**Evaluation.** We report plain accuracy on the test set.
