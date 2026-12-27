"""Classification with a multilayer perceptron."""

import numpy as np

from layers import Activation, Dense
from loss_functions import CrossEntropy
from neural_network import NeuralNetwork
from optimizers import GradientDescent


def pipeline(Xtr, ytr, Xte, yte, seed):
    np.random.seed(seed)

    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    std[std == 0] = 1.0
    Xtr, Xte = (Xtr - mean) / std, (Xte - mean) / std
    n_classes = int(ytr.max()) + 1

    clf = NeuralNetwork(optimizer=GradientDescent(learning_rate=0.002, momentum=0.9), loss=CrossEntropy)
    clf.add(Dense(64, input_shape=(Xtr.shape[1],)))
    clf.add(Activation('relu'))
    clf.add(Dense(64))
    clf.add(Activation('relu'))
    clf.add(Dense(n_classes))
    clf.add(Activation('softmax'))
    clf.fit(Xtr, ytr, n_iterations=20, batch_size=64)

    y_pred = np.argmax(clf.predict(Xte), axis=1)
    return float(np.mean(y_pred == yte))
