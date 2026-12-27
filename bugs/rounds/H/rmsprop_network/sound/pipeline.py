"""Classification with a multilayer perceptron trained by RMSprop."""

import numpy as np

from data_manipulation import shuffle_data, to_categorical
from layers import Activation, Dense
from loss_functions import CrossEntropy
from neural_network import NeuralNetwork
from optimizers import RMSprop


def pipeline(Xtr, ytr, Xte, yte, seed):
    np.random.seed(seed)

    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    std[std == 0] = 1.0
    Xtr, Xte = (Xtr - mean) / std, (Xte - mean) / std
    n_classes = int(ytr.max()) + 1
    Xtr, ytr = shuffle_data(Xtr, ytr)

    clf = NeuralNetwork(optimizer=RMSprop(learning_rate=0.005), loss=CrossEntropy)
    clf.add(Dense(64, input_shape=(Xtr.shape[1],)))
    clf.add(Activation('relu'))
    clf.add(Dense(64))
    clf.add(Activation('relu'))
    clf.add(Dense(n_classes))
    clf.add(Activation('softmax'))
    clf.fit(Xtr, to_categorical(ytr.astype(int), n_classes), n_epochs=30, batch_size=64)

    y_pred = np.argmax(clf.predict(Xte), axis=1)
    return float(np.mean(y_pred == yte))
