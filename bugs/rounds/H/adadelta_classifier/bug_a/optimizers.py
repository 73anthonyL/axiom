import numpy as np


class Adadelta():
    def __init__(self, rho=0.95, eps=1e-6):
        self.E_w_updt = np.array([]) # Running average of squared parameter updates
        self.E_grad = np.array([]) # Running average of the squared gradient of w
        self.w_updt = np.array([]) # Parameter update
        self.eps = eps
        self.rho = rho

    def update(self, w, grad_wrt_w):
        # Gradient clipping to avoid exploding grads
        grad_at_w = np.clip(grad_wrt_w, -1, 1)

        # If not initialized
        if not self.w_updt.any():
            self.w_updt = np.zeros(np.shape(w))
            self.E_w_updt = np.zeros(np.shape(w))
            self.E_grad = np.zeros(np.shape(grad_at_w))

        # Update average of gradients at w
        self.E_grad = self.rho * self.E_grad + (1 - self.rho) * np.power(grad_at_w, 2)

        RMS_delta_w = np.sqrt(self.E_w_updt + self.eps)
        RMS_grad = np.sqrt(self.E_grad + self.eps)

        # Adaptive learning rate
        adaptive_lr = RMS_delta_w * np.linalg.pinv(RMS_grad).T

        # Calculate the update
        self.w_updt = adaptive_lr * grad_at_w

        # Update the running average of w updates
        self.E_w_updt = self.rho * self.E_w_updt + (1 - self.rho) * np.power(self.w_updt, 2)

        return w - self.w_updt
