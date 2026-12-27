## Method

We classify with Bayesian linear regression on class indicators, using the conjugate Gaussian model with known noise precision (Bishop, 2006, Section 3.3).

**Preprocessing.** Each feature is centred and divided by its standard deviation, both estimated on the training set; a feature with zero standard deviation is only centred. The same transformation is applied to the test set. A constant feature equal to one is then appended to provide the intercept.

**Model.** For each class we fit a separate regression whose target is +1 for training examples of that class and −1 for all others (one-versus-rest). The weights have a zero-mean isotropic Gaussian prior with precision α = 0.01. The intercept weight has the same prior as the other weights. The observation noise is Gaussian with precision β = 1. Both hyperparameters are fixed in advance, shared by all classes, and not re-estimated from the data.

**Learning.** The posterior is computed sequentially. The training examples are put in a random order, the same for all classes, and presented once in mini-batches of 50, the last of which may be smaller. Each mini-batch adds β times its Gram matrix to the posterior precision matrix, which starts at αI, and β times its feature–target products to the precision-weighted mean, which starts at zero. The covariance is obtained by inverting the full precision matrix. Because the model is conjugate, the posterior after the last mini-batch is the one that a single update on the whole training set would give, so neither the order nor the batch size changes the solution beyond rounding.

**Prediction.** A test example is scored under each class by the mean of the predictive distribution, that is, the inner product of its features with the posterior mean weights. The predictive variance is not used. The example is assigned to the class with the largest score.

**Evaluation.** We report plain accuracy on the test set.
