# Method

We learn a representation of tabular rows without labels and then fit a linear classifier on it.

**Preprocessing.** Every column is standardised with its mean and standard deviation over the
training rows; the same constants are applied to the test rows. Constant columns are only centred.

**Encoder.** The encoder is a network with ReLU layers of 128 and 32 units; the 32-dimensional
output is the representation h. A linear projection head maps h to 16 dimensions. Weights use He
initialisation, biases start at zero.

**Pre-training.** This stage uses the training inputs only, never the labels. A view of a row is
made by replacing each entry, independently with probability 0.3, by the value of the same column in
a uniformly drawn training row. For a batch of n rows we draw two views of each and project all 2n.
The loss is the normalised, temperature-scaled cross-entropy: for each of the 2n projections, a
softmax over its cosine similarities, divided by temperature 0.1, to the other 2n - 1 projections,
where the target is the other view of the same row. We average over the 2n anchors. We train for 20
epochs with batches of 128 reshuffled each epoch, using Adam (learning rate 0.003, betas 0.9 and
0.999) with decoupled weight decay 0.0001 on the weight matrices. A last batch of a single row is
skipped.

**Classifier.** The projection head is discarded and the encoder is frozen. Training and test rows
are encoded once each, uncorrupted. The representations are standardised with training-row
statistics. On them we fit multinomial logistic regression with penalty (0.001 / 2) ||W||^2 on the
weights, by L-BFGS with at most 200 iterations, on all labelled training rows.

**Evaluation.** We report the plain accuracy of the classifier on the test rows. The test rows are
used for nothing else, and no setting is tuned per dataset.
