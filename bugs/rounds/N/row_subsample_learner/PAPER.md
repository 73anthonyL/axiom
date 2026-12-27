## Method

We train a multinomial logistic regression classifier on a random subsample of the training set.

**Subsampling.** From the training set we draw 400 examples uniformly at random without replacement; if fewer than 400 are available, all of them are used. The features and the labels are subsampled with the same randomly drawn row indices, so every retained feature vector keeps its own label. The draw is not stratified by class. It is made once, and the remaining training examples are not used at any later stage. Subsampling applies to training only: predictions are made for every test example.

**Preprocessing.** Features are standardised to zero mean and unit variance. The means and standard deviations are estimated on the subsample, not on the full training set, and are then applied to the test set. Features that are constant in the subsample are only centred.

**Classifier.** The model is a linear softmax classifier fitted by minimising the cross-entropy summed over the subsample plus an L2 penalty ½‖W‖² on the weights (inverse regularisation strength C = 1). The intercepts are not penalised, and all examples and classes have equal weight. Optimisation uses L-BFGS, started from zero, with at most 300 iterations and a gradient tolerance of 10⁻⁴. With two classes the model reduces to ordinary binary logistic regression. No hyperparameter is tuned.

**Prediction.** A test example is assigned to the class with the highest predicted probability.

**Evaluation.** We report plain accuracy on the full test set.
