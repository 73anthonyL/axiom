## Method

We use random forests of entropy-based decision trees in a one-versus-rest arrangement, on coarsely discretised inputs.

**Preprocessing.** Each feature is replaced by the index (0 to 3) of its quartile bin. The three bin edges are the 25%, 50% and 75% quantiles of the feature on the training set, and the same edges are applied to the test set. A value equal to an edge goes to the upper bin. No other scaling is used.

**Forests.** For each of the *K* classes a separate forest is trained to distinguish that class from the rest. A budget of 20 trees is divided between the classes, so each forest has max(1, ⌊20/*K*⌋) trees. Every tree is grown on the complete training set, without bootstrap resampling; the trees differ only through the random choice of candidate features. At each node, min(3, *d* − 1) of the *d* features are drawn without replacement, and all midpoints between consecutive distinct values in the node are considered as thresholds. The split with the largest information gain is taken, with entropy measured in nats.

**Stopping.** Trees have a maximum depth of 4. A node becomes a leaf if it holds 10 or fewer examples, if none of the drawn features varies within it, or if the best gain does not exceed 0.01. Trees are not pruned. A leaf stores the proportions of the two classes among its training examples.

**Prediction and evaluation.** The score of a class is the leaf proportion of that class averaged over the trees of its forest. A test example receives the class with the highest score; equal scores are resolved in favour of the class that comes first in label order. We report plain accuracy on the test set.
