# Method: a noisy top-2 mixture of experts for tabular classification

**Preprocessing.** Columns that are constant in the training data are removed. The others are standardised to zero mean and unit variance with statistics computed on the training rows only, and the same transformation is applied to the test rows.

**Model.** The classifier combines 6 experts. Each expert is a network with one hidden layer of 32 ReLU units and a softmax output. A linear gate scores the experts for every input; the two highest-scoring experts are kept and their scores are normalised with a softmax, so all other experts get weight zero. The predicted class distribution is the gate-weighted average of the experts' class probabilities.

Expert weights use He normal initialisation and gate weights are drawn from a normal distribution with standard deviation 0.01. All biases start at zero.

**Regularisation.** During training only, Gaussian noise with standard deviation 0.5 is added to the gate scores before the top-2 selection, and dropout with rate 0.3 is applied to the hidden units of the experts. Both are switched off at test time.

**Objective.** We minimise the mean negative log-likelihood of the mixture, plus 0.05 times a load-balancing penalty: the squared coefficient of variation, across experts, of the total gate weight in the mini-batch.

**Optimisation.** We use AdamW with a peak learning rate of 0.003, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8 and a decoupled weight decay of 0.01 on weight matrices but not on biases. The learning rate rises linearly over the first 10% of all parameter updates and then decays towards zero along a half cosine over the remaining updates; it is adjusted after every update. The global gradient norm is clipped at 1. Training lasts 25 epochs with mini-batches of 32 rows, reshuffled every epoch.

**Evaluation.** There is no validation set and no early stopping. We report the accuracy of the final weights on the test rows.
