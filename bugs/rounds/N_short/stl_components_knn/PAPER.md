# Method

We remove trend and seasonality from each example with a robust seasonal-trend decomposition based on loess (STL) and classify the remainder with nearest neighbours. We keep at most 250 training examples and read each as a series over its standardised features, in the given order, shortened to at most 12 points by averaging neighbouring features. STL is applied to every series with period 4, a seasonal window of 7 and two robustness updates. The remainder is classified by 5-nearest neighbours with Euclidean distance and majority voting. We report accuracy on the test set.
