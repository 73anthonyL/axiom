# Method

We use a kernel density classifier: the density of each class is estimated separately by a Parzen estimator, and a test example is assigned to the class under which it is least outlying, that is, has the smallest negative log-density. Classes are treated as equally probable. Features are standardised with training statistics. We use a Gaussian kernel with a single bandwidth shared by all classes, chosen from {0.2, 0.35, 0.6, 1.0, 1.7} by accuracy on a stratified held-out quarter of the training set. The densities are then re-estimated on all training data. We report test accuracy.
