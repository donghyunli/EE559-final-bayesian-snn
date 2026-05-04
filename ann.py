"""
Iso-architecture ANN baseline (784 -> 256 -> 128 -> 10) with ReLU.
Deterministic and Bayesian (Bayes by Backprop) variants share the same
3-layer topology used by the SNN, so accuracy & energy comparisons are fair.
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from layers import LinearLayer
from bayes_layers import BayesianLinearLayer


def relu(x):
    return np.maximum(x, 0.0)


class ANN:
    """Deterministic 3-layer MLP, ReLU activations, no time dimension."""

    def __init__(self):
        self.fc1 = LinearLayer(784, 256)
        self.fc2 = LinearLayer(256, 128)
        self.fc3 = LinearLayer(128, 10)
        self._cache = {}

    def forward(self, x):
        h1 = self.fc1.forward(x)
        a1 = relu(h1)
        h2 = self.fc2.forward(a1)
        a2 = relu(h2)
        logits = self.fc3.forward(a2)
        self._cache = {'h1': h1, 'h2': h2, 'a1': a1, 'a2': a2}
        # post-ReLU activation sparsity (fraction of nonzero units) -- diagnostic only
        self.act_density = (float((a1 > 0).mean()), float((a2 > 0).mean()))
        return logits

    def backward(self, d_logits):
        d_a2 = self.fc3.backward(d_logits)
        d_h2 = d_a2 * (self._cache['h2'] > 0)
        d_a1 = self.fc2.backward(d_h2)
        d_h1 = d_a1 * (self._cache['h1'] > 0)
        self.fc1.backward(d_h1)

    def zero_grad(self):
        self.fc1.zero_grad(); self.fc2.zero_grad(); self.fc3.zero_grad()

    def params_and_grads(self):
        return [(self.fc1.W, self.fc1.dW), (self.fc1.b, self.fc1.db),
                (self.fc2.W, self.fc2.dW), (self.fc2.b, self.fc2.db),
                (self.fc3.W, self.fc3.dW), (self.fc3.b, self.fc3.db)]


class BayesianANN:
    """Bayes-by-Backprop variant: each Linear becomes a BayesianLinearLayer."""

    def __init__(self, prior_sigma=1.0, rho_init=-5.0):
        self.fc1 = BayesianLinearLayer(784, 256, prior_sigma, rho_init)
        self.fc2 = BayesianLinearLayer(256, 128, prior_sigma, rho_init)
        self.fc3 = BayesianLinearLayer(128, 10,  prior_sigma, rho_init)
        self._cache = {}

    def forward(self, x, sample=True):
        h1 = self.fc1.forward(x, sample=sample)
        a1 = relu(h1)
        h2 = self.fc2.forward(a1, sample=sample)
        a2 = relu(h2)
        logits = self.fc3.forward(a2, sample=sample)
        self._cache = {'h1': h1, 'h2': h2}
        self.act_density = (float((a1 > 0).mean()), float((a2 > 0).mean()))
        return logits

    def backward(self, d_logits):
        d_a2 = self.fc3.backward(d_logits)
        d_h2 = d_a2 * (self._cache['h2'] > 0)
        d_a1 = self.fc2.backward(d_h2)
        d_h1 = d_a1 * (self._cache['h1'] > 0)
        self.fc1.backward(d_h1)

    def kl(self):
        return self.fc1.kl() + self.fc2.kl() + self.fc3.kl()

    def add_kl_gradients(self, kl_weight):
        self.fc1.add_kl_gradients(kl_weight)
        self.fc2.add_kl_gradients(kl_weight)
        self.fc3.add_kl_gradients(kl_weight)

    def zero_grad(self):
        self.fc1.zero_grad(); self.fc2.zero_grad(); self.fc3.zero_grad()

    def params_and_grads(self):
        return [(self.fc1.W_mu,  self.fc1.dW_mu),
                (self.fc1.W_rho, self.fc1.dW_rho),
                (self.fc1.b_mu,  self.fc1.db_mu),
                (self.fc1.b_rho, self.fc1.db_rho),
                (self.fc2.W_mu,  self.fc2.dW_mu),
                (self.fc2.W_rho, self.fc2.dW_rho),
                (self.fc2.b_mu,  self.fc2.db_mu),
                (self.fc2.b_rho, self.fc2.db_rho),
                (self.fc3.W_mu,  self.fc3.dW_mu),
                (self.fc3.W_rho, self.fc3.dW_rho),
                (self.fc3.b_mu,  self.fc3.db_mu),
                (self.fc3.b_rho, self.fc3.db_rho)]
