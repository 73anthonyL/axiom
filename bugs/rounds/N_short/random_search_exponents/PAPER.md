# Method

We use a soft-margin support vector machine with a Gaussian (RBF) kernel and choose its two hyperparameters by random search. Features are standardised with training statistics. The kernel width γ is drawn through its decimal exponent, uniformly from the integers −4 to 0, and the penalty C is drawn log-uniformly from [0.1, 100]. We evaluate 4 random configurations by accuracy on a stratified held-out quarter of the training set and retrain the best one on the whole training set. Multi-class problems are handled by one-versus-one voting. We report plain accuracy on the test set.
