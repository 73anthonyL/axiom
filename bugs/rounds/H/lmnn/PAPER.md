# Method

We learn a Mahalanobis metric with large margin nearest neighbour (LMNN) and classify with a nearest neighbour rule in the learned space.

**Data preparation.** The learner is deterministic, so each repetition works on a random 80% of the training rows, drawn without replacement. Features that are constant on the retained rows are removed. The others are standardised to zero mean and unit variance, with statistics from the retained rows, and the same transformation is applied to the test rows.

**Metric learning.** We learn a square linear map L, initialised at the identity, by minimising the LMNN objective with a unit margin on squared distances. The pull and push terms are weighted equally (0.5 each). Every point has k = 3 target neighbours, its nearest points of the same class under the Euclidean distance on the standardised features. They stay fixed.

Candidate impostors are determined once, at the initial metric. A pair of points from different classes is a candidate if its squared distance is smaller than one plus the squared distance from either member to its third target neighbour. This candidate set is not renewed. At each step, the margin constraints that are violated under the current L are identified among the candidates, and they define the loss and gradient. All classes are treated jointly in one metric.

**Optimisation.** We use full-batch gradient descent on L with an initial step size of 1e-4. A step that raises the objective is rejected, the step size is halved, and the step is tried again from the same L. After each accepted step the step size grows by 1%. At most 38 updates are made. From the 20th update onward, optimisation stops as soon as the objective changes by less than 0.001. No further regularisation or dimensionality reduction is applied.

**Classification.** The retained training rows and the test rows are mapped by L. Each test point receives the majority label of its 3 nearest training points in Euclidean distance, with unweighted votes. We report plain test accuracy.
