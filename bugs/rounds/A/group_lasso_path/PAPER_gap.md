# Method

We train a small network whose inputs are regularised by a group lasso, and choose the strength of
the penalty on held-out rows by following a path from no penalty to a strong one.

**Data.** From the training rows we hold out 30%, stratified by class, as a validation set; the rest
is the fitting set. Columns are standardised with the mean and standard deviation of the fitting
set. Constant columns are only centred.

**Model.** A network with ReLU layers of 64 and 32 units and a softmax output. Weights use He
initialisation, with the output layer scaled by 0.1; biases start at zero.

**Objective.** Mean cross-entropy plus lambda times the sum, over input columns, of the Euclidean
norm of the first-layer weights leaving that column. The first term is minimised by SGD with
momentum 0.9 and batches of 64, reshuffled every epoch. After each update the penalty is applied by
its proximal step: each column's weight vector is scaled by max(0, 1 - t / norm), where t is the
learning rate times lambda.

**Path.** Lambda takes the value 0 and then 10 geometrically spaced values from 0.01 to 1, in
increasing order. Each value is trained for 5 epochs, starting from the weights reached at the
previous value, with the momentum reset to zero. One path is thus 55 epochs. We run 3 paths from
independent initialisations on the same split.

**Selection.** Validation accuracy is measured after every epoch. Within a path we keep the weights
of the epoch with the highest validation accuracy, the earliest in a tie, and among the paths we
take the one whose kept weights score highest on validation. These weights are the final model;
it is not refitted on the validation rows.

**Evaluation.** We report the plain accuracy of the final model on the test rows. The test rows play
no part in training or selection.
