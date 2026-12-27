## Method

We use a feed-forward neural network with batch normalisation.

**Preprocessing.** Features are standardised with the training-set mean and standard deviation, and the test set is transformed with the same statistics. Features that are constant on the training set are centred and left unscaled. Labels are one-hot encoded.

**Architecture.** The network has two hidden layers of 128 units each. Each hidden layer consists of a fully connected map with bias, a ReLU non-linearity, and then batch normalisation, so normalisation is applied to the activations after the ReLU. A final fully connected layer with a softmax gives the class probabilities.

**Batch normalisation.** During training each unit is normalised by the mean and the (biased) variance of the current mini-batch, with 0.01 added to the variance before the square root, and is then scaled and shifted by learned parameters γ and β, which start at one and zero. Running estimates of the mean and variance are initialised with the statistics of the first mini-batch and updated as exponential averages with momentum 0.99. These running estimates replace the mini-batch statistics at test time.

**Training.** We minimise the cross-entropy loss, with gradients summed over the examples of a mini-batch. All parameters, including γ and β, are trained by stochastic gradient descent with learning rate 0.001 and classical momentum 0.9, in which the velocity accumulates raw gradients and is multiplied by the learning rate when applied. Weights are initialised uniformly on [−1/√m, 1/√m], where m is the number of inputs of the layer, and biases are initialised to zero. Training lasts 10 epochs with mini-batches of 128 examples. The data are reshuffled every epoch, and the remainder that does not fill a mini-batch is skipped in that epoch. We use no weight decay, dropout, learning-rate schedule or early stopping.

**Evaluation.** The predicted class is the one with the largest output probability. We report plain test accuracy.
