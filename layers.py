import numpy as np

class LinearLayer:
    """
    Standard fully-connected layer: Y = X @ W.T + b
    Works on [T, B, N_in] input → [T, B, N_out] output.
    Gradients accumulated over T timesteps.
    """

    def __init__(self, in_features, out_features):
        # He initialization (good for ReLU-like activations)
        scale = np.sqrt(2.0 / in_features)
        self.W = (np.random.randn(out_features, in_features) * scale).astype(np.float32)
        self.b = np.zeros(out_features, dtype=np.float32)

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._input = None  # saved for backward

    def forward(self, x):
        """
        x: [T, B, N_in]  or  [B, N_in]
        returns: same leading dims, last dim = N_out
        """
        self._input = x
        return x @ self.W.T + self.b   # broadcasting over T, B

    def backward(self, d_out):
        """
        d_out: [T, B, N_out] (SNN) or [B, N_out] (ANN)
        returns d_x with same leading dims as input
        accumulates dW, db
        """
        if d_out.ndim == 3:
            self.dW = np.einsum('tbo,tbi->oi', d_out, self._input)
            self.db = d_out.sum(axis=(0, 1))
        else:
            self.dW = d_out.T @ self._input
            self.db = d_out.sum(axis=0)
        d_x = d_out @ self.W
        return d_x

    def zero_grad(self):
        self.dW[:] = 0
        self.db[:] = 0
