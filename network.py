import numpy as np
from layers import LinearLayer
from neurons import LIFNeuron

class SpikingNet:
    """
    3-layer SNN with Poisson rate coding.

    Rate coding:
        - Raw pixel values x in [0, 1] are treated as spike probabilities.
        - At each of T timesteps, a Bernoulli sample x_t ~ Bernoulli(x)
          produces a binary spike train [T, B, 784].
        - Every layer (including fc1) consumes spikes -> spike-driven
          (AC-only) energy model applies throughout.

    Architecture:
        Input spikes [T, B, 784]
            -> Linear(784, 256) -> LIF -> spikes [T, B, 256]
            -> Linear(256, 128) -> LIF -> spikes [T, B, 128]
            -> Linear(128, 10)                    [T, B, 10]
        Output: sum over T -> [B, 10] logits (rate decoding for loss).
        The last layer has no LIF (raw summed currents -> softmax CE).
    """

    def __init__(self, T=8, tau=0.5, v_th=1.0):
        self.T = T
        self.input_rate = 0.0  # mean input spike rate (for energy analysis)

        # layers
        self.fc1 = LinearLayer(784, 256)
        self.fc2 = LinearLayer(256, 128)
        self.fc3 = LinearLayer(128, 10)

        # LIF neurons per layer
        self.lif1 = LIFNeuron(tau=tau, v_th=v_th)
        self.lif2 = LIFNeuron(tau=tau, v_th=v_th)
        self.lif3 = LIFNeuron(tau=tau, v_th=v_th)

    def forward(self, x):
        """
        x: [B, 784]  raw pixel values in [0, 1] (used as spike probabilities)
        returns logits: [B, 10]  (sum of output currents over T)
        also returns spike_records for visualization
        """
        # Rate coding: Poisson-like Bernoulli sampling at each timestep.
        # x_t[t] ~ Bernoulli(x)  ->  binary spike train [T, B, 784]
        rand = np.random.random_sample((self.T,) + x.shape).astype(np.float32)
        x_t = (rand < x[None, ...]).astype(np.float32)
        self.input_rate = float(x_t.mean())

        # Reset neuron states
        self.lif1.reset()
        self.lif2.reset()
        self.lif3.reset()

        # Layer 1
        h1 = self.fc1.forward(x_t)              # [T, B, 256]
        s1 = self.lif1.forward(h1)              # [T, B, 256] spikes

        # Layer 2
        h2 = self.fc2.forward(s1)               # [T, B, 128]
        s2 = self.lif2.forward(h2)              # [T, B, 128] spikes

        # Layer 3 (output): NO LIF — use raw summed current as logits
        h3 = self.fc3.forward(s2)               # [T, B, 10]
        # sum over T directly (no spike firing at output)
        logits = h3.sum(axis=0)                 # [B, 10]

        spike_records = {'s0': x_t, 's1': s1, 's2': s2, 'h3': h3}
        return logits, spike_records

    def backward(self, d_logits):
        """
        d_logits: [B, 10]
        BPTT through T timesteps.
        """
        # output layer: no LIF, gradient flows straight through sum over T
        d_h3 = np.stack([d_logits] * self.T, axis=0)   # [T, B, 10]

        # Layer 3 backward
        d_s2 = self.fc3.backward(d_h3)         # [T, B, 128]

        # Layer 2 backward
        d_h2 = self.lif2.backward(d_s2)        # [T, B, 128]
        d_s1 = self.fc2.backward(d_h2)         # [T, B, 256]

        # Layer 1 backward
        d_h1 = self.lif1.backward(d_s1)        # [T, B, 256]
        self.fc1.backward(d_h1)                # accumulates dW, db

    def zero_grad(self):
        self.fc1.zero_grad()
        self.fc2.zero_grad()
        self.fc3.zero_grad()

    def params_and_grads(self):
        return [
            (self.fc1.W, self.fc1.dW),
            (self.fc1.b, self.fc1.db),
            (self.fc2.W, self.fc2.dW),
            (self.fc2.b, self.fc2.db),
            (self.fc3.W, self.fc3.dW),
            (self.fc3.b, self.fc3.db),
        ]
