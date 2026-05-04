import numpy as np

class ATanSurrogate:
    """
    Arctangent surrogate gradient.
    Forward : Heaviside(v - v_th)
    Backward: alpha / (1 + (alpha * (v - v_th))^2) * pi  (derivative of atan)
    """
    def __init__(self, alpha=2.0):
        self.alpha = alpha

    def forward(self, v, v_th):
        return (v >= v_th).astype(np.float32)

    def backward(self, v, v_th):
        return self.alpha / (2 * (1 + (self.alpha * (v - v_th)) ** 2))


class SigmoidSurrogate:
    """
    Sigmoid surrogate gradient.
    Forward : Heaviside(v - v_th)
    Backward: alpha * sigmoid(alpha*(v-v_th)) * (1 - sigmoid(alpha*(v-v_th)))
    """
    def __init__(self, alpha=4.0):
        self.alpha = alpha

    def forward(self, v, v_th):
        return (v >= v_th).astype(np.float32)

    def backward(self, v, v_th):
        sig = 1 / (1 + np.exp(-self.alpha * (v - v_th)))
        return self.alpha * sig * (1 - sig)
