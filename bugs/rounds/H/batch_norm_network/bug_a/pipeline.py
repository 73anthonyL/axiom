"""Classification with a batch-normalised multilayer perceptron."""

import numpy as np

from layers import Activation, BatchNormalization, Dense
from loss_functions import CrossEntropy
from neural_network import NeuralNetwork
from optimizers import GradientDescent


def pipeline(Xtr, ytr, Xte, yte, seed):
    np.random.seed(seed)

    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    std[std == 0] = 1.0
    Xtr, Xte = (Xtr - mean) / std, (Xte - mean) / std
    n_classes = int(ytr.max()) + 1

    clf = NeuralNetwork(optimizer=GradientDescent(learning_rate=0.001, momentum=0.9), loss=CrossEntropy)
    clf.add(Dense(128, input_shape=(Xtr.shape[1],)))
    clf.add(Activation('relu'))
    clf.add(BatchNormalization())
    clf.add(Dense(128))
    clf.add(Activation('relu'))
    clf.add(BatchNormalization())
    clf.add(Dense(n_classes))
    clf.add(Activation('softmax'))
    clf.fit(Xtr, ytr, n_iterations=10, batch_size=128)

    y_pred = np.argmax(clf.predict(Xte), axis=1)
    return float(np.mean(y_pred == yte))
