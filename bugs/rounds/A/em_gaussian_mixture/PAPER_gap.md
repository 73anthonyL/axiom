# Method

**Preprocessing.** Columns that are constant on the training split are removed. The rest are centred and scaled to unit standard deviation using training statistics, which are also applied to the test split.

**Model.** Mixture discriminant analysis. Each class c has its own mixture of 3 full-covariance Gaussians (fewer if the class has under 6 points), and the class prior is its training frequency.

**Regularisation.** Let P be the pooled within-class covariance of the scaled training data plus 0.01 I. P is computed once and is the same prior target for every component of every class. In each M-step, component j with soft count n_j and weighted scatter S_j about its updated mean takes the MAP covariance under a conjugate prior centred on P: a weighted average of S_j / n_j and P in which the weight of P fades as n_j grows. Means and mixing weights are the usual responsibility-weighted estimates.

**Fitting.** Each class mixture is fitted by expectation-maximisation. It is initialised from hard assignments given by k-means++ seeding followed by 5 Lloyd iterations. EM runs for at most 30 iterations and stops early when the mean log-likelihood per point improves by less than 1e-4. Densities are evaluated through Cholesky factors, with diagonal jitter only if factorisation fails.

**Prediction.** The class maximising log prior plus log mixture likelihood.

**Reported metric.** Plain accuracy on the test split. The seed controls the initialisation.
