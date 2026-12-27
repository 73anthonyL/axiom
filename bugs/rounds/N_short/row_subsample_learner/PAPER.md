# Method

We train a multinomial logistic regression classifier on a random subsample of the training set. From the training set we draw 400 examples uniformly at random without replacement, keeping each feature vector with its label; the remaining training examples are not used. Features are standardised to zero mean and unit variance with the statistics of the subsample. The classifier has an L2 penalty with inverse regularisation strength C = 1 and is fitted with L-BFGS. No hyperparameter is tuned. Predictions are made for every test example, and we report accuracy on the full test set.
