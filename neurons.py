import numpy as np
from surrogate import ATanSurrogate

class LIFNeuron:
    """
    Leaky Integrate-and-Fire neuron (numpy).

    Dynamics (per timestep t):
        V[t] = tau * V[t-1] + I[t]       # integrate (leak via tau < 1)
        spike[t] = H(V[t] - v_th)         # fire if above threshold
        V[t] = V[t] * (1 - spike[t])      # soft reset to 0

    Surrogate gradient (backward):
        dL/dI[t] = dL/dspike[t] * surrogate'(V[t], v_th)
        dL/dV[t-1] += tau * dL/dI[t]     # gradient flows back through leak
    """

    def __init__(self, tau=0.5, v_th=1.0, surrogate=None):
        self.tau   = tau
        self.v_th  = v_th
        self.surr  = surrogate if surrogate is not None else ATanSurrogate()

        # saved for backward
        self.v_history     = []   # [T+1, B, N]  V[0] is initial (zeros)
        self.spike_history = []   # [T,   B, N]
        self.input_history = []   # [T,   B, N]  I[t]

    def reset(self):
        self.v_history     = []
        self.spike_history = []
        self.input_history = []

    def forward(self, inputs):
        """
        inputs: [T, B, N]  (real-valued current from linear layer)
        returns spikes: [T, B, N]
        """
        T, B, N = inputs.shape
        V = np.zeros((B, N), dtype=np.float32)
        self.v_history = [V.copy()]

        spikes = []
        for t in range(T):
            I_t = inputs[t]                         # [B, N]
            V   = self.tau * V + I_t                # integrate
            s   = self.surr.forward(V, self.v_th)   # fire
            V   = V * (1.0 - s)                     # soft reset

            self.input_history.append(I_t.copy())
            self.v_history.append(V.copy())         # V after reset
            self.spike_history.append(s.copy())
            spikes.append(s)

        return np.stack(spikes, axis=0)             # [T, B, N]

    def backward(self, d_spikes):
        """
        d_spikes: [T, B, N]  upstream gradient w.r.t. spikes
        returns  d_inputs: [T, B, N]  gradient w.r.t. input current I[t]
        """
        T = len(self.spike_history)
        d_inputs = []

        d_V_next = np.zeros_like(self.spike_history[0])  # dL/dV flowing from t+1

        for t in reversed(range(T)):
            # V before reset = tau*V[t-1] + I[t]
            # We need V_before to compute surrogate grad.
            # V_before = v_history[t+1] + spike[t]*v_th  (reverse the reset)
            V_before = self.v_history[t + 1] + self.spike_history[t] * self.v_th

            surr_grad = self.surr.backward(V_before, self.v_th)  # [B, N]

            # total gradient at V_before:
            # from spike path: d_spikes[t] * surr_grad
            # from next step's leak: tau * d_V_next  (V[t] after reset feeds t+1)
            d_V_before = d_spikes[t] * surr_grad + self.tau * d_V_next

            d_inputs.insert(0, d_V_before)          # dL/dI[t] = dL/dV_before
            d_V_next = d_V_before                   # propagate to t-1 via tau

        return np.stack(d_inputs, axis=0)           # [T, B, N]
