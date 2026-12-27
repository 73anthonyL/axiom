# Bagged discriminant analysis with shrunken covariances

## Method

**Preprocessing.** Every column is clipped to the range between its 1% and 99% training quantiles, then standardised with the mean and standard deviation of the clipped training values. Columns whose two quantiles coincide, which includes constant ones, are removed. Test rows use the training limits and statistics.

**Base classifier.** Each member is a Gaussian discriminant with its own mean and covariance per class. Let S_k be the maximum-likelihood covariance of class k and S the pooled within-class covariance, that is, the average outer product of the rows after subtracting the mean of their own class. We first form B_k = 0.5 S_k + 0.5 S and then C_k = 0.95 B_k + 0.05 t_k I, where t_k is the average diagonal entry of B_k. The score of class k is log pi_k - 0.5 log det C_k - 0.5 (x - m_k)' C_k^-1 (x - m_k), where pi_k is the class frequency and m_k the class mean. A softmax over the scores gives class probabilities.

**Ensemble.** We fit 30 members. Each member draws its own bootstrap sample, taken with replacement within every class so that class sizes are preserved, and its own random subset of the columns, taken without replacement. The draws are independent across members, and all estimates of a member come from its own sample. The ensemble averages the members' class probabilities. The weight of a member is proportional to (h + 1) / (n + 2), where h of the n training rows left out of its bootstrap sample are classified correctly. The class with the highest averaged probability is predicted.

**Settings.** All settings are fixed in advance and are the same for every dataset; none is tuned.

**Evaluation.** We report plain accuracy on the test rows.
