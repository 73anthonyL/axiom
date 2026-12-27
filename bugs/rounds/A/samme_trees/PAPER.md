# Method

We classify tabular rows with multi-class AdaBoost (SAMME) over shallow histogram trees.

**Preprocessing.** Each column is mapped to at most 16 integer codes. The cut points are the 1/16,
..., 15/16 quantiles of the column over the training rows; a column with at most 16 distinct values
is cut midway between neighbouring values instead. A row's code is the number of cut points strictly
below its value. Test rows are coded with the training cut points. Trees do not depend on column
scale, so there is no other scaling.

**Base learner.** A binary tree of depth 4, grown level by level. A split on column j at bin b sends
rows with code at most b to the left and all others to the right. We take the split with the largest
decrease in weighted Gini impurity among those that leave at least 0.001 of the total weight on each
side. A node with no improving split is not divided. A
leaf predicts its class of largest total weight. Each tree sees a fresh random half of the columns,
rounded up.

**Boosting.** Row weights start at 1/n. In each of 100 rounds we fit a tree to the weighted rows and
compute its weighted training error e, clipped below at 1e-10. If e is at least 1 - 1/K, for K
classes, the tree is dropped and the weights stay as they are. Otherwise its vote is
alpha = 0.5 [log((1 - e) / e) + log(K - 1)], where 0.5 is the learning rate. The current weight of
every misclassified row is multiplied by exp(alpha), and all weights are rescaled to sum to one.

**Prediction.** Each tree adds its alpha to the class it predicts, and the class with the largest
total wins. There is no early stopping and no tuning.

**Evaluation.** We report plain accuracy on the test rows, which are used for nothing else.
