# Nystrom softmax regression with a hand-written L-BFGS

## Method

**Preprocessing.** Each column is centred and divided by its standard deviation, both computed on the training rows, and clipped to [-6, 6]. Constant columns become zero. Test rows use the training statistics.

**Features.** We approximate the Gaussian kernel k(x, z) = exp(-||x - z||^2 / (2 sigma^2)). From the training rows we pick 200 landmarks L with the k-means++ rule: the first at random, each further one with probability proportional to its squared distance from the nearest landmark so far. The width sigma is 0.7 times the median Euclidean distance over pairs of distinct landmarks. With the eigendecomposition k(L, L) = U S U^T, a row x is mapped to phi(x) = S^(-1/2) U^T k(L, x), so that inner products of the features reproduce the Nystrom approximation of the kernel. Eigenvalues below 1e-6 times the largest are dropped with their eigenvectors. A constant feature is appended as intercept.

**Model and loss.** Multinomial logistic regression on phi(x). We minimise the mean cross-entropy over the training rows plus (lambda / 2) times the squared Frobenius norm of the weights, with lambda = 5e-5 and the intercept left out of the penalty.

**Optimiser.** Full-batch L-BFGS from zero weights, with 10 stored pairs, the usual scaling of the initial inverse Hessian, and a weak Wolfe line search by bracketing and bisection (constants 1e-4 and 0.9, at most 25 trials). It stops when the largest absolute gradient entry of the objective falls below 1e-5, or after 150 iterations. The problem is convex, so this is its minimum up to the tolerance.

**Reported number.** Plain accuracy on the test rows of the final weights. All settings are fixed in advance and the test rows are used for nothing else.
