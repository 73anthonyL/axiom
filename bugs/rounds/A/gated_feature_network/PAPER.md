## Method

**Preprocessing.** Columns that are constant on the training split are removed. The remaining columns are standardised with the training mean and standard deviation, and the same transform is applied to the test split. Values are then clipped to [-6, 6].

**Model.** Each input feature j is multiplied by a learned gate g_j = sigmoid(a_j), with a_j initialised to 2. The gated input passes through two fully connected layers of 64 ReLU units, each followed by inverted dropout with rate 0.3, and a linear output layer with softmax over the k classes. Weights are drawn from N(0, 2 / fan_in) and biases start at zero. Dropout is a training-time regulariser only; predictions are made with the full network and are deterministic for a trained model.

**Objective.** For each mini-batch we minimise

  mean cross-entropy + 0.02 * mean_j g_j + (0.001 / 2) * sum of squared weights,

where the last term covers the weight matrices of the three linear layers (not biases or gate parameters). The gate term encourages the network to switch off uninformative inputs.

**Optimisation.** Adam (beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8) with a cosine learning-rate schedule decaying from 0.01 towards zero over all steps. We train for 40 epochs with batches of 64, reshuffling every epoch (the last batch may be smaller). The model after the final step is used; there is no early stopping or model selection.

**Reported metric.** Plain accuracy of the arg-max class on the test split.
