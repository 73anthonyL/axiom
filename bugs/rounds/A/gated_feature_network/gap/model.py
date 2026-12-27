"""Two-hidden-layer classifier behind a feature gate."""
import numpy as np

from layers import Linear, ReLU, Dropout, FeatureGate, softmax


class GatedNet:
    def __init__(self, n_features, n_classes, hidden, dropout, rng):
        self.n_classes = n_classes
        self.gate = FeatureGate(n_features)
        self.fc1 = Linear(n_features, hidden, rng)
        self.act1 = ReLU()
        self.drop1 = Dropout(dropout, rng)
        self.fc2 = Linear(hidden, hidden, rng)
        self.act2 = ReLU()
        self.drop2 = Dropout(dropout, rng)
        self.out = Linear(hidden, n_classes, rng)

    def forward(self, X, training=True):
        H = self.gate.forward(X)
        H = self.drop1.forward(self.act1.forward(self.fc1.forward(H)), training)
        H = self.drop2.forward(self.act2.forward(self.fc2.forward(H)), training)
        return softmax(self.out.forward(H))

    def backward(self, dS):
        """Backpropagate the gradient with respect to the logits."""
        dH = self.out.backward(dS)
        dH = self.act2.backward(self.drop2.backward(dH))
        dH = self.fc2.backward(dH)
        dH = self.act1.backward(self.drop1.backward(dH))
        dZ = self.fc1.backward(dH)
        self.gate.backward(dZ)

    def linear_layers(self):
        return [self.fc1, self.fc2, self.out]

    def parameters(self):
        params = [self.gate.a]
        for layer in self.linear_layers():
            params += [layer.W, layer.b]
        return params

    def gradients(self):
        grads = [self.gate.da]
        for layer in self.linear_layers():
            grads += [layer.dW, layer.db]
        return grads

    def predict(self, X):
        return np.argmax(self.forward(X, training=False), axis=1)
