# Method

**Overview.** We build a classifier from one-class models: one isolation forest per class decides which classes are plausible for an example, and the distance to the class means decides among them.

**Preprocessing.** All features are standardised to zero mean and unit variance with training-set statistics, which are also applied to the test set. The complete training set is used.

**Per-class detectors.** For every class *c*, an isolation forest is fitted only to the training examples of that class. Each forest has 25 trees. Each tree is grown on a subsample of min(256, *n_c*) examples drawn without replacement, where *n_c* is the size of the class, with all features available for splitting and the usual depth limit of ⌈log₂ of the subsample size⌉. The contamination is set to 0.1, so the decision threshold is the 10 % quantile of the scores that the forest gives to its own training examples; an example whose score falls below it is called anomalous for class *c*. The forests of all classes start from the same random seed. Only the binary decision is used afterwards, not the anomaly score.

**Decision rule.** Let *a_c*(*x*) ∈ {0, 1} be the anomaly decision of the detector of class *c*, and let *d_c*(*x*) be the Euclidean distance, in the standardised space, between *x* and the mean of all training examples of class *c*, including those that its detector calls anomalous. We predict

ŷ(*x*) = argmin_c [ *d_c*(*x*) + *a_c*(*x*) · (*D* + 1) ],

where *D* is the largest distance between any test example and any class mean. Every class that accepts *x* is thereby ranked before every class that rejects it. Among the accepting classes the nearest mean wins, and if all detectors reject *x*, the nearest mean among all classes is chosen. Exact ties go to the class that comes first in sorted label order. The rule applies unchanged to any number of classes.

**Evaluation.** We report plain accuracy on the test set.
