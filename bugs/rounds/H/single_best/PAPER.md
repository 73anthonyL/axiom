# Method

We generate a pool of classifiers by bagging and use the single best member, chosen on held-out data, as the final classifier.

**Data split.** The training data are divided at random into two halves, stratified by class. The first half is used to train the pool and the second half only to select from it. Features are used in their original scale, without preprocessing.

**Pool generation.** The pool holds 50 decision trees, grown with the Gini criterion to a maximum depth of 6 and not pruned. Each tree is trained on a bootstrap sample, drawn with replacement, whose size is half the number of rows in the pool-training half. Each tree also sees its own random subset of half of the features, drawn without replacement and fixed for the whole tree. All features in that subset are considered at every split. Trees handle several classes directly and predict the majority class of the leaf.

**Selection.** Every tree is applied, on its own feature subset, to the selection half, and its accuracy there is computed as the fraction of correctly labelled rows. The tree with the highest accuracy is selected. If several trees share the highest accuracy, the one generated first is taken. The selected tree is used as it is and is not retrained on the full training data.

**Prediction.** Test points are labelled by the selected tree alone; the other 49 trees play no part in the prediction. We report plain test accuracy.
