# Method: Snapshot Ensembles from a Cyclic Learning Rate

**Preprocessing.** Every input column is shifted to zero mean and scaled to unit variance using statistics of the training split only. The same transform is applied to the test split. A column that is constant on the training split is centred and left unscaled.

**Model.** A fully connected network with two hidden layers of 64 ReLU units and a softmax output over the k classes. Dropout with rate 0.1 is applied after each hidden activation during training (inverted scaling), and is switched off for prediction. Weights are drawn from a zero-mean normal with variance 2 / fan-in; biases start at zero.

**Loss.** Cross entropy averaged over the mini-batch.

**Optimiser.** Stochastic gradient descent with momentum 0.9 (v ← 0.9 v + g, θ ← θ − η v). L2 weight decay of 5e-4 is added to the gradient of the weight matrices, not the biases. Mini-batches have 64 rows; the training rows are reshuffled every epoch and the final short batch is kept.

**Schedule.** Training runs for 5 cycles of 8 epochs each. Within a cycle the learning rate η is updated at every step and follows half a cosine from 0.1 towards 0, then restarts at 0.1. Weights and momentum carry over between cycles.

**Snapshot averaging.** A copy of the weights is saved at the last step of every cycle. For a test row, the softmax probabilities of all 5 snapshots are averaged with equal weight, and the class with the largest average is predicted. No snapshot is selected or discarded.

**Reported metric.** Plain accuracy on the test split.
