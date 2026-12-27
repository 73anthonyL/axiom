# Method

We classify by nearest neighbours in a low-dimensional space obtained with principal component analysis (PCA).

**Data and preprocessing.** The procedure itself is deterministic, so variation between repetitions comes from the training sample: in each repetition we draw 80% of the training observations (rounded down) uniformly at random without replacement, without stratifying by class, and discard the rest. All quantities below are estimated on this subsample only. Each feature is rescaled to the interval [0, 1] by subtracting its training minimum and dividing by its training range. A feature that is constant in the subsample is only shifted, with its range taken to be one. Test observations are rescaled with the same minima and ranges and are not clipped, so they may fall outside the unit interval.

**Dimensionality reduction.** The principal directions are found from a singular value decomposition of the mean-centred training matrix. We order the directions by decreasing singular value and keep the first three (all of them if there are fewer than three features). The mean is removed for estimating the directions only. To obtain the scores, the rescaled observations, training and test alike, are multiplied directly by the matrix of the three directions without subtracting the mean. This moves all scores by the same constant vector and leaves the distances between them unchanged. The components are not whitened, so each keeps its own variance and the leading component has the largest influence on distances. Class labels play no part in this step.

**Classification.** A k-nearest-neighbour classifier with k = 5 is fitted to the three-dimensional training scores. It uses the Euclidean distance and an unweighted majority vote among the five neighbours, which covers any number of classes directly. A tied vote goes to the class that comes first in label order.

**Evaluation.** We report plain accuracy on the test set, that is, the fraction of test observations whose predicted class equals the true one.
