# Method

We study classification from unbalanced training data with a balanced random forest (Chen et al., 2004).

**Unbalanced training sample.** The training set is made unbalanced artificially. With the classes sorted by label, the first, third, fifth and so on keep all their observations. Each of the others (second, fourth, and so on) is reduced to a random 20% of its observations, rounded down, but to no fewer than 12, or to all of them if the class has fewer than 12. The test set is left as it is. Features are used without scaling.

**Balanced sampling.** Every tree receives its own training sample, drawn in two steps. First, the unbalanced training set is under-sampled at random: the smallest class is kept whole, and every other class is reduced to the size of the smallest by drawing without replacement. Second, a bootstrap sample is drawn with replacement from this balanced set, with as many draws as the set has observations. The bootstrap is taken over the pooled balanced set and is not stratified, so classes are balanced in expectation while their exact counts vary from tree to tree. Both steps are repeated independently for each tree.

**Trees.** The forest has 100 classification trees, split by the Gini impurity. At each node, the best split is searched among a random subset of √d of the d features, rounded down. Trees are grown without a depth limit or pruning until the leaves are pure or cannot be split further. A node needs at least two observations to be split, and a leaf may hold a single observation. No class weights are used.

**Prediction.** For each test observation, the class proportions in the leaves it reaches are averaged over the 100 trees, and the class with the highest average is predicted. Ties go to the class that comes first in label order.

**Evaluation.** We report plain accuracy on the test set, not weighted by class. The random seed determines the reduction of the classes, the under-sampling, the bootstrap samples and the feature subsets.
