# Method

**Preprocessing.** Each column is centred and divided by its standard deviation, both estimated on the training split only; columns with no spread are centred only. The same transform is applied to the test split, and values are clipped to [-8, 8].

**Model.** A multilayer perceptron with two hidden layers of 64 units. Each hidden layer is a linear map, batch normalisation and ReLU. Batch normalisation uses mini-batch statistics while training and exponential running averages (momentum 0.1) at test time. A linear output layer follows. Weights use He-normal initialisation (output weights scaled by 0.1); biases start at zero.

**Loss.** Softmax cross-entropy with label smoothing 0.05, averaged over the mini-batch.

**Optimiser.** AdamW with beta1 = 0.9, beta2 = 0.99, epsilon = 1e-8 and decoupled weight decay on linear weights only: at each update with learning rate lr they are multiplied by (1 - 0.02 lr) before the Adam step.

**Schedule.** The learning rate is set per update step: linear warm-up to 0.04 over the first 10% of all updates, then cosine decay to zero over the remaining updates.

**Training.** 30 epochs with batch size 64, reshuffled each epoch; the incomplete final batch is dropped. There is no validation split, early stopping or checkpoint selection: the network after the last update is the one evaluated.

**Reported metric.** Plain classification accuracy of that final network on the test split. The seed controls initialisation and shuffling.
