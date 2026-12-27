"""Classification with a softmax output layer trained by Adadelta."""

import numpy as np

from layers import Activation, DenseLayer
from loss_functions import CrossEntropy
from multilayer_perceptron import NeuralNetwork
from optimizers import Adadelta


def pipeline(Xtr, ytr, Xte, yte, seed):
    np.random.seed(seed)

    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    std[std == 0] = 1.0
    Xtr, Xte = (Xtr - mean) / std, (Xte - mean) / std
    n_classes = int(ytr.max()) + 1

    clf = NeuralNetwork(n_iterations=40, batch_size=32, optimizer=Adadelta(), loss=CrossEntropy)
    clf.add(DenseLayer(n_classes, input_shape=(Xtr.shape[1],)))
    clf.add(Activation('softmax'))
    clf.fit(Xtr, ytr)

    y_pred = clf.predict(Xte)
    return float(np.mean(y_pred == yte))
