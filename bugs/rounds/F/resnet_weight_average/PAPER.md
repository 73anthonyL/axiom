# Method

**Preprocessing.** Each input column is standardised with the mean and standard deviation of the training rows (columns that are constant in training are only centred), and the result is clipped to [-5, 5]. Test rows are transformed with the training statistics.

**Model.** A linear stem maps the inputs to 64 units. Three residual blocks follow, each computing x + Linear(Dropout(ReLU(Linear(LayerNorm(x))))) with 96 hidden units and dropout rate 0.25. The head is LayerNorm, ReLU and a linear layer with one output per class. Weights are drawn from a zero-mean normal distribution scaled by the inverse square root of the fan-in; biases start at zero.

**Loss and optimiser.** We minimise softmax cross-entropy with AdamW (beta1 = 0.9, beta2 = 0.99, decoupled weight decay 0.02 applied to weight matrices only) on shuffled minibatches of 64 rows for 14 epochs. The learning rate rises linearly to 0.003 over the first 10% of steps and then follows a cosine curve down to 5% of that value.

**Weight averaging.** After every optimiser step we update an exponential moving average of all parameters. The decay at step t is min(0.98, t / (t + 10)). The averaged weights, not the final iterates, are used for prediction, with dropout switched off.

**Reported result.** We train once on the full training split, with no validation-based selection, and report plain accuracy on the test split.
