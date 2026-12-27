# Method

**Overview.** We use a nearest-centroid classifier in which each class is represented by one k-Shape centroid and similarity is the shape-based, shift-invariant cross-correlation.

**Preprocessing.** At most 400 training examples are kept, drawn uniformly at random without replacement. Features are standardised with the mean and variance of this subset. Each example is then read as a series over its *d* features, in the given order, with three channels: the values, their first difference (central differences inside, one-sided at the ends), and the same operator applied to the first difference. Finally, every channel of every series is z-normalised on its own; constant channels are only centred.

**Similarity.** For two series, the cross-correlations of the three channels are summed at each lag and divided by the product of the two norms taken over all channels. The similarity is the maximum over all lags from −(*d* − 1) to *d* − 1, so the channels share one shift.

**Class centroids.** k-Shape with a single cluster is run separately on the examples of each class. The centroid starts as a randomly chosen example of the class, with one initialisation. In each iteration, all examples are aligned to the current centroid at their best lag, with zero padding and without renewed normalisation. Shape extraction is then applied to each channel separately: the new centroid channel is the leading eigenvector of *QᵀSQ*, where *S* is the uncentred scatter matrix of the aligned channel and *Q* the centring matrix. Its sign is the one with the smaller sum of Euclidean distances to the aligned examples. The centroid is z-normalised per channel. At most 10 iterations are made. From the second one on, we stop if the mean squared shape-based distance (one minus similarity) changes by less than 10⁻⁶ or increases, and keep the previous centroid.

**Prediction.** A test example receives the class whose centroid has the highest similarity; ties go to the first class in label order. We report plain test accuracy.
