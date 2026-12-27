# Method

We use softmax regression (multinomial logistic regression), a linear classifier that models all classes jointly, trained by mini-batch gradient descent on the cross-entropy loss with an L2 penalty.

**Preprocessing.** Each feature is standardised to zero mean and unit variance with the training mean and standard deviation, and the same transformation is applied to the test set. Features that are constant on the training set are centred only.

**Model.** The model has one weight vector and one bias per class, with no reference class. Labels are integers starting at zero and are one-hot encoded. The number of classes is the largest training label plus one.

**Training.** Weights are initialised from a normal distribution with mean 0 and standard deviation 0.01, and biases are initialised at zero. We train for 60 epochs with a constant learning rate η = 0.005, without momentum or early stopping. The training set is reshuffled before every epoch and divided into 14 mini-batches of equal size. Observations left over by this division are added to the last mini-batch. For a mini-batch B with inputs X_B, one-hot targets Y_B and predicted probabilities P_B, the updates are

W ← W − η [ X_Bᵀ (P_B − Y_B) + λW ],

b ← b − η Σ_{i∈B} (p_i − y_i),

with λ = 0.5. The gradient of the loss is therefore summed over the observations of the mini-batch and not averaged, and the full penalty term λW is applied at every one of the 14 updates in an epoch. The biases are not penalised. The parameters after the last epoch are used for prediction.

**Prediction and evaluation.** A test observation is assigned to the class with the highest predicted probability. An exact tie goes to the lowest class label. We report plain accuracy on the test set. The random seed determines the initial weights and the order of the observations.
