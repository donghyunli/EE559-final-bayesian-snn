"""
MDN-SNN networks: deterministic and Bayesian variants.

Both share the SpikingNet backbone (fc1+LIF, fc2+LIF) and differ only in:
  - whether the linear layers are deterministic or BayesianLinear
  - the output is split into two heads (z and π) instead of a single softmax head.

Output heads operate on the time-summed pre-activation features so that the
mixture distribution is itself a "rate-decoded" quantity, consistent with the
deterministic SNN's treatment of fc3.
"""
import numpy as np
from layers import LinearLayer
from neurons import LIFNeuron
from bayes_layers import BayesianLinearLayer


class MDNSpikingNet:
    """Deterministic SNN with a Mixture-of-Softmaxes output head."""

    def __init__(self, T=8, tau=0.5, v_th=1.0, K=3):
        self.T = T; self.K = K
        self.fc1 = LinearLayer(784, 256)
        self.fc2 = LinearLayer(256, 128)
        self.fc3_z  = LinearLayer(128, K * 10)
        self.fc3_pi = LinearLayer(128, K)
        self.lif1 = LIFNeuron(tau=tau, v_th=v_th)
        self.lif2 = LIFNeuron(tau=tau, v_th=v_th)
        self.input_rate = 0.0

    def forward(self, x):
        rand = np.random.random_sample((self.T,) + x.shape).astype(np.float32)
        x_t = (rand < x[None, ...]).astype(np.float32)
        self.input_rate = float(x_t.mean())
        self.lif1.reset(); self.lif2.reset()

        h1 = self.fc1.forward(x_t);  s1 = self.lif1.forward(h1)
        h2 = self.fc2.forward(s1);   s2 = self.lif2.forward(h2)
        h3z  = self.fc3_z.forward(s2)         # [T, B, K*10]
        h3pi = self.fc3_pi.forward(s2)        # [T, B, K]

        B = x.shape[0]
        z        = h3z.sum(axis=0).reshape(B, self.K, 10)   # [B, K, 10]
        pi_tilde = h3pi.sum(axis=0)                         # [B, K]

        spike_records = {'s0': x_t, 's1': s1, 's2': s2}
        return z, pi_tilde, spike_records

    def backward(self, dz, dpi_tilde):
        B = dz.shape[0]
        dh3z  = np.broadcast_to(dz.reshape(B, -1)[None],
                                (self.T, B, self.K * 10)).copy()
        dh3pi = np.broadcast_to(dpi_tilde[None],
                                (self.T, B, self.K)).copy()

        d_s2 = self.fc3_z.backward(dh3z) + self.fc3_pi.backward(dh3pi)
        d_h2 = self.lif2.backward(d_s2)
        d_s1 = self.fc2.backward(d_h2)
        d_h1 = self.lif1.backward(d_s1)
        self.fc1.backward(d_h1)

    def zero_grad(self):
        for L in (self.fc1, self.fc2, self.fc3_z, self.fc3_pi):
            L.zero_grad()

    def params_and_grads(self):
        return [(self.fc1.W, self.fc1.dW), (self.fc1.b, self.fc1.db),
                (self.fc2.W, self.fc2.dW), (self.fc2.b, self.fc2.db),
                (self.fc3_z.W, self.fc3_z.dW), (self.fc3_z.b, self.fc3_z.db),
                (self.fc3_pi.W, self.fc3_pi.dW), (self.fc3_pi.b, self.fc3_pi.db)]


class BayesianMDNSpikingNet:
    """
    Bayesian SNN (Bayes by Backprop) with a Mixture-of-Softmaxes head.
    Both the backbone (fc1, fc2) and the head (fc3_z, fc3_pi) are Bayesian.
    """

    def __init__(self, T=8, tau=0.5, v_th=1.0, K=3,
                 prior_sigma=1.0, rho_init=-5.0):
        self.T = T; self.K = K
        kw = dict(prior_sigma=prior_sigma, rho_init=rho_init)
        self.fc1 = BayesianLinearLayer(784, 256, **kw)
        self.fc2 = BayesianLinearLayer(256, 128, **kw)
        self.fc3_z  = BayesianLinearLayer(128, K * 10, **kw)
        self.fc3_pi = BayesianLinearLayer(128, K, **kw)
        self.lif1 = LIFNeuron(tau=tau, v_th=v_th)
        self.lif2 = LIFNeuron(tau=tau, v_th=v_th)
        self.input_rate = 0.0

    def forward(self, x, sample=True):
        rand = np.random.random_sample((self.T,) + x.shape).astype(np.float32)
        x_t = (rand < x[None, ...]).astype(np.float32)
        self.input_rate = float(x_t.mean())
        self.lif1.reset(); self.lif2.reset()

        h1 = self.fc1.forward(x_t, sample=sample);  s1 = self.lif1.forward(h1)
        h2 = self.fc2.forward(s1,  sample=sample);  s2 = self.lif2.forward(h2)
        h3z  = self.fc3_z.forward(s2,  sample=sample)
        h3pi = self.fc3_pi.forward(s2, sample=sample)

        B = x.shape[0]
        z        = h3z.sum(axis=0).reshape(B, self.K, 10)
        pi_tilde = h3pi.sum(axis=0)

        spike_records = {'s0': x_t, 's1': s1, 's2': s2}
        return z, pi_tilde, spike_records

    def backward(self, dz, dpi_tilde):
        B = dz.shape[0]
        dh3z  = np.broadcast_to(dz.reshape(B, -1)[None],
                                (self.T, B, self.K * 10)).copy()
        dh3pi = np.broadcast_to(dpi_tilde[None],
                                (self.T, B, self.K)).copy()

        d_s2 = self.fc3_z.backward(dh3z) + self.fc3_pi.backward(dh3pi)
        d_h2 = self.lif2.backward(d_s2)
        d_s1 = self.fc2.backward(d_h2)
        d_h1 = self.lif1.backward(d_s1)
        self.fc1.backward(d_h1)

    def kl(self):
        return (self.fc1.kl() + self.fc2.kl()
                + self.fc3_z.kl() + self.fc3_pi.kl())

    def add_kl_gradients(self, kl_weight):
        for L in (self.fc1, self.fc2, self.fc3_z, self.fc3_pi):
            L.add_kl_gradients(kl_weight)

    def zero_grad(self):
        for L in (self.fc1, self.fc2, self.fc3_z, self.fc3_pi):
            L.zero_grad()

    def params_and_grads(self):
        out = []
        for L in (self.fc1, self.fc2, self.fc3_z, self.fc3_pi):
            out += [(L.W_mu,  L.dW_mu),  (L.W_rho, L.dW_rho),
                    (L.b_mu,  L.db_mu),  (L.b_rho, L.db_rho)]
        return out
