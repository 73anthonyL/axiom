# Latent-query attention over table columns

## Method

**Preprocessing.** Each column is centred and divided by its standard deviation, both computed on the training rows, and clipped to [-5, 5]. Constant columns become zero. Test rows use the training statistics.

**Model.** Column j with scaled value x_j becomes a token relu(x_j a_j + b_j) of width 10, with its own learned vectors a_j and b_j. Six learned queries of width 12 attend to the tokens. Keys and values are linear maps of the tokens to width 12. The attention weights of a query are the softmax over columns of the query-key products divided by sqrt(12), and its output is the weighted sum of the values. The six outputs are concatenated and passed through a dense relu layer with 64 units and a linear layer that gives one score per class. Linear maps start from Glorot uniform values, queries and a_j from a normal distribution, b_j from U(-1, 1).

**Regularisation.** Inverted dropout is applied during training only: whole tokens are dropped at rate 0.1 and hidden units at rate 0.4. Every mini-batch is augmented with mixup: each row draws lambda from Beta(0.4, 0.4) and a partner row from the same batch, and the input and the one-hot target of the row are both replaced by lambda times their own value plus (1 - lambda) times the partner's.

**Training.** The loss is the mean softmax cross-entropy against the mixed targets. We use Adam (beta1 0.9, beta2 0.99, epsilon 1e-8) with decoupled weight decay 0.01 on all parameters except the dense-layer biases, and clip the global gradient norm to 1. Training lasts 360 updates with batches of 64 rows. The rows are reshuffled at the start of each pass and an incomplete last batch is skipped. The learning rate rises linearly to 0.01 over the first 40 updates and then follows a half cosine to zero. All training rows are used and the last weights are kept.

**Reported number.** Plain accuracy of the final model on the test rows.
