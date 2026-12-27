# Method: second-order boosting on feature histograms with vector-valued leaves

**Preprocessing.** Each column is replaced by integer bin codes. The bin edges are the 15 interior quantiles that cut the training values into 16 groups of equal size, with repeated edges merged; test rows are coded with the same edges. A column that is constant in the training data has one bin and is never split. No other scaling is used.

**Model.** The classifier is an additive ensemble of regression trees passed through a softmax. A single tree is added per round, and every leaf holds one value per class. Initial scores are the logarithms of the training class frequencies, computed with one pseudo-count per class.

**Tree construction.** For the softmax cross-entropy we compute, per row and class, the gradient g = p - y and the diagonal second derivative h = p(1 - p). Trees grow level by level to a maximum depth of 4. With G and H denoting sums of g and h over a node, a node scores the sum over classes of G² / (H + λ); a split's gain is half the increase in this score from parent to children. We take the best split over all sampled columns and bin boundaries, provided its gain exceeds 1e-6 and each child has at least 5 rows. Leaf values are -G / (H + λ), where λ is an L2 penalty.

**Boosting.** We run 80 rounds with a learning rate of 0.1. For every round, half of the training rows and half of the columns are drawn afresh, uniformly without replacement, and the tree is built on them. The scores of all training rows are updated after each round, and gradients are recomputed from the updated scores.

**Evaluation.** The number of rounds is fixed in advance, and no validation data are used. We report the accuracy of the complete ensemble on the test rows.
