# Method

**Preprocessing.** Columns are standardised with the mean and standard deviation of the training split (constant columns get unit scale). Test data use the same statistics.

**Metric learning.** We learn a linear map L into min(16, d) dimensions by Neighbourhood Components Analysis. Point i picks neighbour j != i with probability proportional to exp(-||L x_i - L x_j||^2). The objective is the mean over points of the log of the probability of picking a neighbour of the same class, minus an L2 penalty (coefficient 1e-3, i.e. its gradient is 1e-3 L). L starts at the leading principal directions plus Gaussian noise of standard deviation 0.01, rescaled so that the mean squared norm of the projected training points is one.

**Optimiser.** Gradient ascent with the exact gradient and Adam (beta1 0.9, beta2 0.99), 80 updates on batches of 256 training points drawn without replacement from reshuffled passes. The step size starts at 0.02 and follows a half-cosine to zero.

**Classification.** A test point is assigned by a vote of its k nearest training points in the learned space. A neighbour at squared distance d has weight exp(-(d - d_min)), where d_min is the smallest distance among those k. k is chosen from {1, 3, 5, 9, 15, 25} by leave-one-out accuracy on the training split, ties going to the smaller k.

**Reported metric.** Plain accuracy on the test split.
