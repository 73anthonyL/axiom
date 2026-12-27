# Method

**Preprocessing.** Every column is cut into at most 32 bins at equally spaced quantiles of the training rows; repeated cut points are merged, so a constant column has one bin and is ignored. Test values are assigned to bins with the training cut points. No other scaling is applied.

**Model.** The score of class c is an intercept plus a sum over columns of a step function of that column's bin, one function per column and class. Class probabilities are the softmax of the scores.

**Fitting.** We minimise the multinomial negative log likelihood by cyclic backfitting. Intercepts start at the log of the add-one smoothed class frequencies and all step functions start at zero. In each of 24 cycles the columns are visited in a fresh random order. A visit computes gradients and diagonal Hessians from the current scores of the whole model, takes one Newton step per bin and class, -G / (H + 2), bounded to [-2, 2], then blends each bin's step with the mean of its two neighbouring bins (weight 0.25 on the neighbours, end bins repeated) and multiplies by a learning rate of 0.25. The update is centred to average zero over the training rows, with the removed offset moved into the intercept, and is applied before the next column is visited.

**Reported result.** The model after the last cycle is evaluated once. We report plain accuracy on the test split; no quantity is tuned or selected using test rows.
