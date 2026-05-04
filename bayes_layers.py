import numpy as np


def _softplus(x):
    # numerically stable softplus
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class BayesianLinearLayer:
    """
    Variational fully-connected layer (Bayes by Backprop, Blundell et al. 2015).

    Each weight has a Gaussian variational posterior q(w) = N(mu, sigma^2)
    with sigma = softplus(rho) to keep sigma > 0.

    Forward (training):  W = mu + sigma * eps,  eps ~ N(0, I)   (reparameterization)
    Forward (eval, mean): W = mu  (MAP-like point estimate, no sampling)

    Prior: p(w) = N(0, prior_sigma^2)  (isotropic Gaussian, fixed).

    KL divergence (closed form, per weight):
        KL(N(mu, sig^2) || N(0, sp^2)) = log(sp/sig) + (sig^2 + mu^2)/(2*sp^2) - 1/2

    Gradients of KL w.r.t. variational params:
        d KL / d mu  = mu / sp^2
        d KL / d sig = -1/sig + sig/sp^2
        d KL / d rho = (d KL / d sig) * sigmoid(rho)

    Bias is also treated as Bayesian for consistency.
    """

    def __init__(self, in_features, out_features, prior_sigma=1.0, rho_init=-5.0):
        # mean: He init (matches deterministic baseline so comparisons are fair)
        scale = np.sqrt(2.0 / in_features)
        self.W_mu = (np.random.randn(out_features, in_features) * scale).astype(np.float32)
        self.b_mu = np.zeros(out_features, dtype=np.float32)

        # rho: small initial sigma so behavior starts close to deterministic
        # softplus(-5) ~= 0.0067
        self.W_rho = np.full((out_features, in_features), rho_init, dtype=np.float32)
        self.b_rho = np.full(out_features, rho_init, dtype=np.float32)

        self.prior_sigma = float(prior_sigma)

        # gradient buffers
        self.dW_mu = np.zeros_like(self.W_mu)
        self.dW_rho = np.zeros_like(self.W_rho)
        self.db_mu = np.zeros_like(self.b_mu)
        self.db_rho = np.zeros_like(self.b_rho)

        self._cache = {}

    # ------- sampling -------
    def _sample(self):
        W_sigma = _softplus(self.W_rho)
        b_sigma = _softplus(self.b_rho)
        eps_W = np.random.randn(*self.W_mu.shape).astype(np.float32)
        eps_b = np.random.randn(*self.b_mu.shape).astype(np.float32)
        W = self.W_mu + W_sigma * eps_W
        b = self.b_mu + b_sigma * eps_b
        self._cache = dict(W=W, b=b, W_sigma=W_sigma, b_sigma=b_sigma,
                           eps_W=eps_W, eps_b=eps_b)
        return W, b

    # ------- forward / backward -------
    def forward(self, x, sample=True):
        """
        x: [..., in_features]
        sample=True  -> draw W ~ q(W) (training, MC inference)
        sample=False -> use posterior mean mu (deterministic eval)
        """
        if sample:
            W, b = self._sample()
        else:
            W, b = self.W_mu, self.b_mu
            self._cache = dict(W=W, b=b)
        self._cache['input'] = x
        return x @ W.T + b

    def backward(self, d_out):
        """
        d_out: [T, B, out]  (shape from SNN; works for [B, out] too via einsum fallback)
        Computes data-loss gradients only (use add_kl_gradients() for KL term).
        """
        x = self._cache['input']
        W = self._cache['W']

        # support both [T, B, N] and [B, N]
        if d_out.ndim == 3:
            dW = np.einsum('tbo,tbi->oi', d_out, x)
            db = d_out.sum(axis=(0, 1))
        else:
            dW = d_out.T @ x
            db = d_out.sum(axis=0)

        # propagate from sampled W back to (mu, rho) via reparameterization
        eps_W = self._cache['eps_W']
        eps_b = self._cache['eps_b']
        sig_W_grad = _sigmoid(self.W_rho)   # d sigma / d rho = sigmoid(rho)
        sig_b_grad = _sigmoid(self.b_rho)

        # W = mu + softplus(rho) * eps
        # dL/dmu  = dL/dW
        # dL/drho = dL/dW * eps * sigmoid(rho)
        self.dW_mu = dW
        self.dW_rho = dW * eps_W * sig_W_grad
        self.db_mu = db
        self.db_rho = db * eps_b * sig_b_grad

        # gradient w.r.t. input (uses sampled W from this forward pass)
        d_x = d_out @ W
        return d_x

    def add_kl_gradients(self, kl_weight):
        """
        Add analytic gradient of KL(q || prior) to the parameter gradient buffers.
        kl_weight scales the KL term in the ELBO (typically 1/n_minibatches).
        """
        sp2 = self.prior_sigma ** 2
        W_sigma = _softplus(self.W_rho)
        b_sigma = _softplus(self.b_rho)

        # dKL/dmu, dKL/dsigma, dKL/drho
        self.dW_mu += kl_weight * (self.W_mu / sp2)
        self.dW_rho += kl_weight * ((-1.0 / W_sigma + W_sigma / sp2) * _sigmoid(self.W_rho))
        self.db_mu += kl_weight * (self.b_mu / sp2)
        self.db_rho += kl_weight * ((-1.0 / b_sigma + b_sigma / sp2) * _sigmoid(self.b_rho))

    def kl(self):
        """Closed-form KL(q || prior), summed over all weights and biases."""
        sp = self.prior_sigma
        sp2 = sp * sp
        W_sigma = _softplus(self.W_rho)
        b_sigma = _softplus(self.b_rho)

        kl_W = (np.log(sp / W_sigma)
                + (W_sigma ** 2 + self.W_mu ** 2) / (2.0 * sp2)
                - 0.5).sum()
        kl_b = (np.log(sp / b_sigma)
                + (b_sigma ** 2 + self.b_mu ** 2) / (2.0 * sp2)
                - 0.5).sum()
        return float(kl_W + kl_b)

    def zero_grad(self):
        self.dW_mu[:] = 0
        self.dW_rho[:] = 0
        self.db_mu[:] = 0
        self.db_rho[:] = 0
