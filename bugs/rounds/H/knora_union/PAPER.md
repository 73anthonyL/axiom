# Method

We use dynamic ensemble selection with the k-nearest oracles union rule (KNORA-U; Ko et al., 2008), which weights the members of a classifier pool separately for every test observation.

**Preprocessing.** Features are standardised to zero mean and unit variance with the mean and standard deviation of the full training set. The same transformation is applied to the test set.

**Data split.** The training set is divided at random, without stratification, into two halves. One half is used to train the pool of classifiers. The other half, the selection set, is held out from the pool and serves only to estimate competence.

**Pool.** The pool consists of 10 decision trees built by bagging. Each tree is trained on a bootstrap sample as large as the pool's half of the data, with all features available at every split. Splits are chosen by the Gini impurity, and trees are fully grown without a depth limit or pruning.

**Dynamic selection.** If all 10 trees predict the same class for a test observation, that class is returned. Otherwise we find the observation's k = 7 nearest neighbours in the selection set by Euclidean distance. The competence of a tree is the number of these seven neighbours that it classifies correctly. Each tree votes for its predicted class with a weight equal to its competence, so a tree that is wrong on all seven neighbours has no influence. Neighbours count equally, whatever their distance. The class with the largest total weight is predicted, which applies unchanged to any number of classes. Ties go to the class that comes first in label order. The same rule covers the case in which no tree classifies any of the neighbours correctly: all totals are then zero and the first class is returned.

**Evaluation.** We report plain accuracy on the test set. The random seed determines the split of the training set, the bootstrap samples and the randomness in growing the trees.
