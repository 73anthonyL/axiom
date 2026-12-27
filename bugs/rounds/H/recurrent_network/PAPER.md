## Method

We classify feature vectors with a simple (Elman) recurrent network that reads the features as a short sequence.

**Preprocessing.** Features that are constant on the training set are removed. The remaining d features are standardised with the training mean and standard deviation, which are also applied to the test set.

**Sequence construction.** The features, in their original order, are cut into T = 5 consecutive blocks of ⌈d/5⌉ features, and block t is the input at time step t. The input width is D = max(⌈d/5⌉, K), where K is the number of classes. Blocks shorter than D are padded with zeros at the end.

**Model.** A single recurrent layer has 32 tanh units and a zero initial state. At every step the state is computed from the current input and the previous state, and a linear map followed by a softmax gives an output of the same width D as the input. No bias terms are used. The first K outputs correspond to the classes.

**Training.** The one-hot class label, extended with zeros to width D, is the target at all five time steps. We minimise the cross-entropy, with gradients summed over time steps and over the examples in a mini-batch. Gradients are computed by backpropagation through time with a truncation length of five steps, which covers the whole sequence. Optimisation uses stochastic gradient descent with learning rate 0.001 and classical momentum 0.9, for 40 epochs with mini-batches of 32. The data are reshuffled every epoch, and examples that do not fill a last mini-batch are skipped in that epoch. Input weights are initialised uniformly on [−1/√D, 1/√D]; recurrent and output weights are initialised uniformly on [−1/√32, 1/√32]. No weight penalty, gradient clipping or early stopping is used.

**Evaluation.** The prediction is the class with the largest output at the last time step, considering only the first K outputs. We report plain test accuracy.
