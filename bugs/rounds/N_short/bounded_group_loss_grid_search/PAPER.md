# Method

We train one-against-rest logistic regressions under a bounded group loss objective, using the grid search variant of the reductions approach of Agarwal et al. The aim is a low loss in the worse of two groups, formed by splitting the training rows at the median of the first feature. For each class, we fit reweighted models on a grid of 9 Lagrange multiplier pairs and keep the one with the best equal-weight trade-off between overall and worst-group zero-one loss on the training set. Test points receive the class with the largest predicted probability. We report test accuracy.
