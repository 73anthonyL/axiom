## Method

We classify with multinomial logistic regression, that is, a single fully connected layer with a bias term followed by a softmax over the K classes. There are no hidden layers and no weight penalty.

**Preprocessing.** Each feature is standardised with the mean and standard deviation of the training set, and the same transformation is applied to the test set. Features that are constant on the training set are centred and left unscaled. Labels are one-hot encoded.

**Objective.** The model is trained with the cross-entropy loss. Predicted probabilities are clipped to [1e-15, 1 − 1e-15] when the loss is differentiated. The error signal at the softmax input is the difference between predicted probabilities and one-hot targets, and gradients are summed, not averaged, over the examples of a mini-batch.

**Optimisation.** Parameters are updated by Adadelta with decay rate ρ = 0.95 and ε = 1e-6, where ε is added inside both square roots. No additional global learning rate is applied. Before it enters the Adadelta accumulators, every component of the summed gradient is clipped to the interval [−1, 1]. The weight matrix and the bias vector keep separate accumulators, both starting at zero.

**Initialisation.** With d input features, all weights and all biases are drawn independently from the uniform distribution on [−1/√d, 1/√d].

**Training schedule.** We train for 40 epochs with mini-batches of 32 examples. The training set is reshuffled at the start of every epoch, and the examples left over after the last full mini-batch are skipped in that epoch. There is no early stopping, and the parameters after the final epoch are used.

**Evaluation.** A test example is assigned to the class with the largest softmax output. We report plain test accuracy.
