## Method

We classify with a multilayer perceptron trained by backpropagation.

**Preprocessing.** Every feature is standardised with its mean and standard deviation on the training set, and the test set is transformed with the same values. Features that are constant on the training set are centred and left unscaled. Labels are one-hot encoded.

**Architecture.** The network has two fully connected hidden layers of 64 units each with ReLU activations, and a fully connected output layer with one unit per class followed by a softmax. All layers have bias terms.

**Initialisation.** The weights of a layer with m inputs are drawn uniformly from [−1/√m, 1/√m]. Biases are set to zero.

**Training.** We minimise the cross-entropy between the softmax outputs and the one-hot labels. Predicted probabilities are clipped to [1e-15, 1 − 1e-15] when the loss is differentiated. Gradients are summed, not averaged, over the examples of a mini-batch. The parameters are updated by stochastic gradient descent with learning rate 0.002 and classical momentum with coefficient 0.9: the velocity is 0.9 times its previous value plus the current gradient, and the parameters move by the learning rate times the velocity. Velocities start at zero.

Training lasts 20 epochs with mini-batches of 64 examples. The training set is reshuffled at the beginning of each epoch, and the examples that remain after the last full mini-batch are skipped in that epoch. We use no weight decay, dropout, learning-rate schedule or early stopping, and the parameters obtained after the last epoch are used for prediction.

**Evaluation.** Each test example is assigned to the class with the highest output probability. We report plain test accuracy.
