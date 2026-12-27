# Method: Gaussian process label regression with evidence-tuned hyperparameters

**Preprocessing.** Columns that are constant in the training data are dropped. The rest are standardised to zero mean and unit variance using training-set statistics, which are also applied to the test rows.

**Model.** Classification is treated as regression on one-hot labels, from which the training class frequencies are subtracted. Each class has its own latent function; the functions are independent a priori but share one zero-mean Gaussian process prior with covariance s² exp(-r² / (2 l²)), where r is the Euclidean distance between two standardised inputs. The lengthscale l is common to all columns. Observations carry Gaussian noise with standard deviation σ.

**Hyperparameters.** We choose l, s and σ by maximising the exact log marginal likelihood, summed over classes, on a class-stratified random subset of 300 training rows. The maximisation runs 40 steps of Adam (learning rate 0.1, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8) on the logarithms of the three parameters, with analytic gradients divided by the number of target entries. It starts from s = 0.5, σ = 0.3 and l equal to the median pairwise distance in the subset. The visited point with the highest evidence is kept.

**Prediction.** With the hyperparameters fixed, we compute a sparse posterior using the subset-of-regressors approximation. Its 400 landmarks are drawn uniformly without replacement from the training rows, and all training rows enter the likelihood. The posterior mean solves the resulting regularised normal equations exactly through Cholesky factorisations. A jitter of 1e-6 is added to the diagonal of the subset and landmark kernel matrices. Class frequencies are added back to the posterior means, and the class with the largest value is predicted.

**Evaluation.** We report the fraction of test rows that are classified correctly. Test rows play no part in scaling, tuning or fitting.
