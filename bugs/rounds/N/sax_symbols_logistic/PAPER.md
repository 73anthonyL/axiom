# Method

**Overview.** We classify each example from its Symbolic Aggregate approXimation (SAX) word. An example with *d* features is read as a univariate series of length *d*, with the features in their given order.

**Preprocessing.** Every feature is standardised to zero mean and unit variance with statistics estimated on the training set, and the same transformation is applied to the test set. This is the only normalisation: the individual series are not z-normalised before they are discretised.

**Symbolic representation.** Each series is first reduced by Piecewise Aggregate Approximation to *S* = min(8, *d*) segments. Segment *i* (*i* = 0, …, *S* − 1) covers the positions from ⌊*i d* / *S*⌋ up to, but not including, ⌊(*i* + 1) *d* / *S*⌋, so that all positions are used and segment lengths differ by at most one. Each segment is represented by its mean. The means are then mapped to an alphabet of five letters, with breakpoints at the 20 %, 40 %, 60 % and 80 % quantiles of the standard normal distribution (approximately −0.84, −0.25, 0.25 and 0.84). A mean that equals a breakpoint receives the higher letter. The breakpoints are fixed in advance and do not depend on the data.

**Classifier.** The word is one-hot encoded by segment, with one indicator for every letter that occurs at that segment in the training set and no reference level removed. A letter that appears at a segment only in the test set is encoded as all zeros for that segment. The indicators are not rescaled. On them we fit a logistic regression with an L2 penalty of inverse strength *C* = 1 and an unpenalised intercept, using L-BFGS with at most 1000 iterations. Problems with more than two classes are handled with the multinomial (softmax) formulation. The complete training set is used.

**Evaluation.** We report plain accuracy on the test set.
