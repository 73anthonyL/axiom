## Method

**Preprocessing.** Every column is standardised with the mean and standard deviation of the training split; columns that are constant there are set to zero. The same transform is applied to the test split.

**Features.** We approximate the Gaussian kernel k(x, x') = exp(-||x - x'||^2 / (2 sigma^2)) with D = 400 random Fourier features, z(x) = sqrt(2 / D) cos(W'x + b). The entries of W are drawn independently from a normal distribution with mean 0 and standard deviation 1 / sigma, and b is uniform on [0, 2 pi). The bandwidth sigma is fixed by the median heuristic: the median Euclidean distance between pairs of training rows (at most 500 rows, sampled at random).

**Classifier.** Ridge regression from z(x) onto one-hot class indicators, with an unpenalised intercept. With centred features Z and targets Y, the weights minimise (1/n) ||Z W - Y||^2 + lambda ||W||^2 and are found in closed form. The predicted class is the one with the largest fitted value, including the intercept.

**Selection of lambda.** 20% of each class in the training split is held out. The median distance is computed on the other 80%, a model is fitted on those rows for every lambda in {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1}, and the lambda with the highest held-out accuracy is kept (ties go to the smaller value). The final model is refitted on the whole training split with the selected lambda and the same sigma and random draw.

**Reported metric.** Plain accuracy on the test split, which plays no part in any choice above.
