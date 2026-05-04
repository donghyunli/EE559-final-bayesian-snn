"""
Mixture-of-Softmaxes (MoS) head utilities for classification (Yang et al. 2018).

Predictive:   p(y|x) = Σ_k π_k(x) · softmax(z_k(x))[y]
Loss:         NLL = -log p(y_true|x)
Gradients (per example, see derivation in report):
   β_k = π_k · s_k[y] / Σ_j π_j · s_j[y]    (posterior responsibility)
   ∂NLL/∂z_k[c]   = β_k · (s_k[c] - 1{c=y})
   ∂NLL/∂π̃_k     = π_k - β_k                (π̃ = pre-softmax mixing logits)

Uncertainty decomposition (intrinsic to the mixture, even without weight sampling):
   Within-mixture aleatoric: H[mixture] = -Σ_y p̄(y) log p̄(y)
   For Bayesian+MDN: combine with weight-sample averaging
   (epistemic = total predictive entropy minus expected within-MC entropy).
"""
import numpy as np


def softmax_axis(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def mdn_predict(z, pi_tilde):
    """
    z:        [B, K, n_cls]   per-component logits
    pi_tilde: [B, K]          mixing logits (raw)
    Returns:  p̄ [B, n_cls], mixture predictive distribution
    """
    pi = softmax_axis(pi_tilde, axis=1)               # [B, K]
    sm = softmax_axis(z, axis=2)                      # [B, K, n_cls]
    return (pi[:, :, None] * sm).sum(axis=1)          # [B, n_cls]


def mdn_loss(z, pi_tilde, y):
    """
    z:        [B, K, n_cls]
    pi_tilde: [B, K]
    y:        [B] int labels
    Returns: nll (scalar mean), dz [B,K,n_cls], dpi_tilde [B,K]
    """
    B, K, n_cls = z.shape
    pi = softmax_axis(pi_tilde, axis=1)               # [B, K]
    sm = softmax_axis(z, axis=2)                      # [B, K, n_cls]
    sk_y = sm[np.arange(B), :, y]                     # [B, K] = s_k[y_true]
    Q = (pi * sk_y).sum(axis=1) + 1e-12               # [B] mixture prob at y_true
    nll = -np.log(Q).mean()

    beta = (pi * sk_y) / Q[:, None]                   # [B, K] posterior responsibility

    # ∂NLL/∂z_k[c] = β_k * (s_k[c] - 1{c=y})
    dz = beta[:, :, None] * sm                        # [B, K, n_cls]
    dz[np.arange(B), :, y] -= beta
    dz /= B

    # ∂NLL/∂π̃_k = π_k - β_k
    dpi_tilde = (pi - beta) / B                       # [B, K]

    return nll, dz, dpi_tilde
