## Method

We classify with a multilayer perceptron whose parameters are optimised by RMSprop.

**Preprocessing.** Features are standardised with the mean and standard deviation of the training set, and the same transformation is applied to the test set. Features that are constant on the training set are centred and left unscaled. Labels are one-hot encoded.

**Architecture.** The network has two fully connected hidden layers of 64 ReLU units each and a fully connected softmax output layer with one unit per class. All layers have biases. The weights of a layer with m inputs are initialised uniformly on [−1/√m, 1/√m], and biases are initialised to zero.

**Training.** We minimise the cross-entropy loss. Predicted probabilities are clipped to [1e-15, 1 − 1e-15] when the loss is differentiated, and gradients are summed, not averaged, over the examples of a mini-batch. RMSprop is used with learning rate 0.005 and decay rate 0.9 for the running average of squared gradients. This average starts at zero and is not bias-corrected. The constant ε = 1e-8 is added to it inside the square root. No momentum is used.

Training lasts 30 epochs with mini-batches of 64 examples. The training set is randomly permuted once before training. The resulting partition into mini-batches is then kept fixed, and the mini-batches are visited in the same order in every epoch. The last mini-batch, which may contain fewer than 64 examples, is included. We use no weight decay, dropout, learning-rate schedule or early stopping, and the parameters after the last epoch are used for prediction.

**Evaluation.** The predicted class is the one with the highest softmax output. We report plain test accuracy.
