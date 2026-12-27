## Method

We classify with k-nearest neighbours in a low-dimensional space obtained by principal component analysis (PCA).

**Preprocessing.** Every feature is standardised to zero mean and unit variance. The means and (population) standard deviations are estimated on the training set and applied unchanged to the test set. Features that are constant on the training set are only centred; their scale is set to one.

**Dimensionality reduction.** PCA is fitted on the standardised training inputs, without using the labels. We form the sample covariance matrix, compute its full eigendecomposition, and keep the eigenvectors that belong to the largest eigenvalues. For inputs with *d* features we retain max(2, ⌊*d*/4⌋) components, so the reduced dimension is about a quarter of the original one and never less than two. Training and test points are centred with the training mean and projected on the retained eigenvectors. The projected coordinates are not whitened, so each component keeps its own variance and leading components weigh more in the distances that follow.

**Classification.** A test point is assigned the majority label among its *k* = 5 nearest training points in the projected space, under the Euclidean distance. All five neighbours have equal votes. When several classes receive the same number of votes, the class that comes first in label order is chosen. The rule handles any number of classes directly, with no decomposition into binary problems.

**Evaluation.** Neither the number of components nor *k* is tuned; both are fixed as above for every data set. We report plain accuracy on the test set.
