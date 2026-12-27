"""Classification with a recurrent network that reads the columns of a row as a sequence."""

import numpy as np

from data_manipulation import to_categorical
from layers import RNN
from loss_functions import CrossEntropy
from neural_network import NeuralNetwork
from optimizers import GradientDescent

TIMESTEPS = 5


def to_sequences(X, n_classes, timesteps=TIMESTEPS):
    """
    Cut the columns into `timesteps` consecutive blocks. The layer's output is as
    wide as its input, so a block is padded with zeros to at least n_classes.
    """
    step = int(np.ceil(X.shape[1] / timesteps))
    seq = np.zeros((X.shape[0], timesteps, max(step, n_classes)))
    for t in range(timesteps):
        block = X[:, t * step:(t + 1) * step]
        seq[:, t, :block.shape[1]] = block
    return seq


def pipeline(Xtr, ytr, Xte, yte, seed):
    np.random.seed(seed)

    keep = Xtr.std(axis=0) > 0
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    Xtr, Xte = (Xtr - mean) / std, (Xte - mean) / std

    n_classes = int(ytr.max()) + 1
    Xtr, Xte = to_sequences(Xtr, n_classes), to_sequences(Xte, n_classes)

    # The network predicts the class after every time step; the last one counts
    target = to_categorical(ytr.astype(int), Xtr.shape[2])
    target = np.repeat(target[:, None, :], TIMESTEPS, axis=1)

    clf = NeuralNetwork(optimizer=GradientDescent(learning_rate=0.001, momentum=0.9), loss=CrossEntropy)
    clf.add(RNN(32, activation='tanh', bptt_trunc=5, input_shape=Xtr.shape[1:]))
    clf.fit(Xtr, target, n_epochs=40, batch_size=32)

    y_pred = np.argmax(clf.predict(Xte)[:, -1, :n_classes], axis=1)
    return float(np.mean(y_pred == yte))
