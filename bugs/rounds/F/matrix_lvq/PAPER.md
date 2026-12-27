# Matrix learning vector quantisation for tabular data

## Method

**Preprocessing.** Columns that are constant in the training data are removed. The others are standardised with their training mean and standard deviation and then clipped to [-5, 5]. Test rows use the training statistics.

**Model.** The classifier consists of labelled prototypes w and a square matrix Omega shared by all of them. The distance of a row x to a prototype is d(x, w) = |Omega (x - w)|^2, and a row receives the label of its closest prototype under this distance. We use three prototypes per class, or one per row if a class has fewer than three rows. They start at the centres of a k-means run inside each class, with k-means++ seeding and 10 Lloyd iterations on Euclidean distances. Omega starts as a multiple of the identity and is rescaled after every update so that its squared entries sum to one.

**Objective.** For a training row, let d+ be the distance to the closest prototype of its own class and d- the distance to the closest prototype of any other class. The relative distance is mu = (d+ - d-) / (d+ + d-). We minimise the mean of sigmoid(4 mu) over a mini-batch. Prototypes and Omega follow the exact gradient of this cost, in which only the two closest prototypes of a row take part.

**Optimisation.** We use stochastic gradient descent with heavy-ball momentum 0.9 and constant learning rates, 0.5 for the prototypes and 0.02 for Omega. Training lasts 50 epochs with batches of 32, reshuffled every epoch, on all training rows. All settings are the same for every dataset.

**Evaluation.** We report plain accuracy on the test rows for the model obtained after the last epoch. Test accuracy is logged during training but plays no part in any decision.
