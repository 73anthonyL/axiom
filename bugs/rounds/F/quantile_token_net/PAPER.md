# Quantile tokens for tabular classification

## Method

**Tokens.** Columns that are constant in the training data are removed. Each remaining column is cut into 8 bins whose inner edges are the 1/8, 2/8, ..., 7/8 quantiles of its training values. A value is replaced by the index of its bin, and every (column, bin) pair is a separate token. Test rows use the training edges, so values outside the training range fall into the first or last bin. No other scaling is applied.

**Network.** Every token has a learned embedding of size 4, drawn from a normal distribution with variance 1/4. The embeddings of a row are concatenated in column order and passed through dropout, a dense layer with 64 units, layer normalisation, a ReLU, dropout again, and a dense output layer with one logit per class. Both dropout layers use rate 0.3 with inverted scaling and are active only during training. The hidden layer has He-normal weights, the output layer normal weights with variance 1/64, and biases start at zero.

**Objective.** We minimise the mean softmax cross-entropy of a mini-batch with label smoothing 0.05, spread evenly over all classes.

**Optimisation.** We use AdamW with beta1 = 0.9, beta2 = 0.999 and epsilon = 1e-8. Decoupled weight decay of 0.01 applies to the embeddings and the dense weights, not to biases or layer-norm parameters. The learning rate climbs linearly from zero to 0.005 during the first 2 epochs and then falls to zero along a half cosine that ends with the last epoch; it is updated at every step. We train for 25 epochs with batches of 64, reshuffled every epoch, on all training rows. There is no early stopping and no tuning per dataset.

**Evaluation.** We report plain accuracy on the test rows, computed once with the weights at the end of training.
