# Method

We balance the training data with Borderline-SMOTE, variant 2, and classify with k-nearest neighbours.

**Unbalanced training data.** Classes are put in label order, and every second class (the second, fourth, and so on) is thinned to a random 20% of its training rows, but to no fewer than 12. The other classes are kept whole, and the test set is not altered. Features are then standardised to zero mean and unit variance with statistics from the thinned training set.

**Over-sampling.** Every class except the largest is over-sampled until it equals the largest class in size. Each class is treated in turn against all others, always starting from the original thinned training set, so synthetic points never serve as neighbours.

For a class c, we find the m = 10 nearest neighbours of each of its points in the whole training set. A point is in danger if at least half, but not all, of these neighbours belong to other classes. Only danger points act as seeds. If a class has none, it is not over-sampled.

For each danger point we then find its k = 5 nearest neighbours in the whole training set, regardless of class. Each synthetic point is made from a pair, a danger point x and one of its neighbours z, drawn uniformly with replacement from all such pairs:

x_new = x + u · v · (z − x), with u ~ U(0, 1),

where v = 1 if z belongs to class c, and v ~ U(0, 0.5), drawn independently for each synthetic point, if z belongs to another class. All synthetic points are labelled c. Distances are Euclidean.

**Classification.** A 5-nearest-neighbour classifier with Euclidean distance and unweighted majority voting is fitted to the original and synthetic points together. We report plain test accuracy.
