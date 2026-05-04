import numpy as np
from bayes_layers import BayesianLinearLayer
from neurons import LIFNeuron


class BayesianSpikingNet:
    """
    3-layer Bayesian SNN with Poisson rate coding.

    Same topology as SpikingNet but every Linear layer is replaced by a
    BayesianLinearLayer (variational Gaussian posterior on weights).
    LIF neurons remain deterministic.

    Forward draws a single weight sample per call (one MC sample), reused
    across all T timesteps. Use sample=False to use posterior means
    (deterministic eval).
    """

    def __init__(self, T=8, tau=0.5, v_th=1.0, prior_sigma=1.0, rho_init=-5.0):
        self.T = T
        self.input_rate = 0.0

        self.fc1 = BayesianLinearLayer(784, 256, prior_sigma=prior_sigma, rho_init=rho_init)
        self.fc2 = BayesianLinearLayer(256, 128, prior_sigma=prior_sigma, rho_init=rho_init)
        self.fc3 = BayesianLinearLayer(128, 10,  prior_sigma=prior_sigma, rho_init=rho_init)

        self.lif1 = LIFNeuron(tau=tau, v_th=v_th)
        self.lif2 = LIFNeuron(tau=tau, v_th=v_th)

    # ---------- forward / backward ----------
    def forward(self, x, sample=True):
        """
        x: [B, 784]  pixels in [0, 1]
        sample: True -> stochastic (training, MC inference)
                False -> use posterior means (deterministic / MAP)
        returns: logits [B, 10], spike_records dict
        """
        # Poisson rate coding
        rand = np.random.random_sample((self.T,) + x.shape).astype(np.float32)
        x_t = (rand < x[None, ...]).astype(np.float32)
        self.input_rate = float(x_t.mean())

        self.lif1.reset()
        self.lif2.reset()

        h1 = self.fc1.forward(x_t, sample=sample)        # [T, B, 256]
        s1 = self.lif1.forward(h1)                        # spikes

        h2 = self.fc2.forward(s1, sample=sample)         # [T, B, 128]
        s2 = self.lif2.forward(h2)

        h3 = self.fc3.forward(s2, sample=sample)         # [T, B, 10]
        logits = h3.sum(axis=0)                           # [B, 10]

        spike_records = {'s0': x_t, 's1': s1, 's2': s2, 'h3': h3}
        return logits, spike_records

    def backward(self, d_logits):
        d_h3 = np.stack([d_logits] * self.T, axis=0)     # [T, B, 10]
        d_s2 = self.fc3.backward(d_h3)                   # [T, B, 128]
        d_h2 = self.lif2.backward(d_s2)                  # [T, B, 128]
        d_s1 = self.fc2.backward(d_h2)                   # [T, B, 256]
        d_h1 = self.lif1.backward(d_s1)                  # [T, B, 256]
        self.fc1.backward(d_h1)

    # ---------- KL helpers ----------
    def kl(self):
        return self.fc1.kl() + self.fc2.kl() + self.fc3.kl()

    def add_kl_gradients(self, kl_weight):
        self.fc1.add_kl_gradients(kl_weight)
        self.fc2.add_kl_gradients(kl_weight)
        self.fc3.add_kl_gradients(kl_weight)

    # ---------- bookkeeping ----------
    def zero_grad(self):
        self.fc1.zero_grad()
        self.fc2.zero_grad()
        self.fc3.zero_grad()

    def params_and_grads(self):
        # order matters: Adam keys by index
        return [
            (self.fc1.W_mu,  self.fc1.dW_mu),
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
            (self.fc3.b_rho, self.fc3.db_rho),
        ]
