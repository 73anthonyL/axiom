# A binned random-cut forest with relevance-weighted columns

## Method

**Preprocessing.** Every column is replaced by an integer code from 0 to 15. The bin edges are the 15 interior quantiles of the column at equal spacing, computed on the training rows, with duplicates merged. The code of a value is the number of edges strictly below it. Test rows use the training edges. No scaling is needed, and a constant column carries a single code.

**Trees.** The forest has 64 trees. Each tree is grown on its own bootstrap sample, as large as the training set. At every node, sqrt(p) of the p columns (rounded) are drawn without replacement. For each drawn column one cut is chosen uniformly among the integer codes from the smallest code in the node up to, but not including, the largest. The column and cut with the lowest size-weighted Gini impurity split the node. Rows whose code is at most the cut go to the left child, all others to the right. A node becomes a leaf when it is pure, holds fewer than 4 rows, sits at depth 12, or has no valid cut. Bootstrap samples, columns and cuts are drawn independently for every tree.

**Column sampling.** Columns are drawn with chances proportional to the square root of the share of their code variance that lies between the class means, computed once on the training rows. Weights are floored at one tenth of the largest.

**Prediction.** A row follows the splitting rule down every tree and collects the class shares of the training rows in the leaf it reaches. Shares are summed over trees, each tree weighted by its accuracy on the training rows that its bootstrap sample left out. The class with the largest sum is predicted.

**Reported number.** Plain accuracy on the test rows, which are used for nothing else.
