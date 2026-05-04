"""
Noise robustness sweep: Gaussian noise of std sigma added to MNIST test images
(then clipped to [0, 1]). For each sigma, evaluate accuracy on all 6 models.

For Bayesian models, also report mean predictive entropy and epistemic
uncertainty -- these should *grow* with sigma (well-calibrated models become
less confident on noisier input).
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from train import load_mnist
from models_registry import load_all


def add_noise(X, sigma, rng):
    if sigma <= 0:
        return X.astype(np.float32)
    noisy = X + rng.normal(0, sigma, size=X.shape).astype(np.float32)
    return np.clip(noisy, 0, 1).astype(np.float32)


def acc_of(predict_fn, X, y, batch_size=256, **kwargs):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, batch_size):
        xb = X[s:s + batch_size]; yb = y[s:s + batch_size]
        p = predict_fn(xb, **kwargs) if kwargs else predict_fn(xb)
        correct += (p.argmax(1) == yb).sum()
    return correct / n


def entropy_of(predict_fn, X, batch_size=256, **kwargs):
    n = X.shape[0]
    h_acc = 0.0
    for s in range(0, n, batch_size):
        xb = X[s:s + batch_size]
        p = predict_fn(xb, **kwargs) if kwargs else predict_fn(xb)
        h_acc += (-(p * np.log(p + 1e-8)).sum(axis=1)).sum()
    return h_acc / n


def epistemic_of(predict_fn_mc_factory, X, M=10, batch_size=256):
    """Compute epistemic = H[mean] - mean[H[p_m]] using M sampled forwards."""
    n = X.shape[0]
    pe_acc = al_acc = 0.0
    for s in range(0, n, batch_size):
        xb = X[s:s + batch_size]
        # Use the predict_mc factory to sample M times manually so we can also
        # compute per-sample entropy (not just the average).
        # The factory takes (x, M) and returns mean_p; we redo the inner loop here.
        probs_acc = None; ent_acc = None
        for _ in range(M):
            p = predict_fn_mc_factory(xb, 1)  # M=1 -> single sample
            if probs_acc is None:
                probs_acc = np.zeros_like(p)
                ent_acc = np.zeros(p.shape[0], dtype=np.float32)
            probs_acc += p
            ent_acc += -(p * np.log(p + 1e-8)).sum(axis=1)
        mean_p = probs_acc / M
        pe = -(mean_p * np.log(mean_p + 1e-8)).sum(axis=1)
        al = ent_acc / M
        pe_acc += pe.sum(); al_acc += al.sum()
    return pe_acc / n, al_acc / n, (pe_acc - al_acc) / n  # H[p̄], aleat, epist


def main(sigmas=(0.0, 0.1, 0.2, 0.3, 0.5, 1.0), n_eval=2000, M=10, seed=0):
    rng = np.random.default_rng(seed)
    _, _, X_test, y_test = load_mnist()
    idx = rng.choice(X_test.shape[0], size=n_eval, replace=False)
    X = X_test[idx].astype(np.float32); y = y_test[idx]
    models = load_all()

    print(f"Noise sweep: sigmas={sigmas}, eval set size={n_eval}, MC samples M={M}\n")

    # Accuracy table (all 6 models, mean-prediction)
    print("=" * 78)
    print("Accuracy (%) vs noise sigma -- mean prediction")
    print("=" * 78)
    print(f"{'sigma':>8}  " + "  ".join(f"{m:>14}" for m in models))
    print("-" * 78)
    acc_table = {m: [] for m in models}
    for sigma in sigmas:
        Xn = add_noise(X, sigma, rng)
        row = f"{sigma:>8.2f}  "
        for name, M_ in models.items():
            a = acc_of(M_['predict_mean'], Xn, y)
            acc_table[name].append(a)
            row += f"{a*100:>13.2f}%  "
        print(row)

    # MC accuracy + epistemic for Bayesian models
    print()
    print("=" * 78)
    print("Bayesian models: MC accuracy / mean predictive entropy / epistemic")
    print("=" * 78)
    bayes_models = [m for m in models if 'Bayes' in m]
    print(f"{'sigma':>8}  " + "  ".join(f"{m:>22}" for m in bayes_models))
    print("-" * 90)
    bayes_table = {m: dict(acc_mc=[], pe=[], al=[], ep=[]) for m in bayes_models}
    for sigma in sigmas:
        Xn = add_noise(X, sigma, rng)
        row = f"{sigma:>8.2f}  "
        for name in bayes_models:
            fn_mc = models[name]['predict_mc']
            a_mc = acc_of(lambda x, fn=fn_mc, M=M: fn(x, M), Xn, y)
            pe, al, ep = epistemic_of(fn_mc, Xn, M=M)
            bayes_table[name]['acc_mc'].append(a_mc)
            bayes_table[name]['pe'].append(pe)
            bayes_table[name]['al'].append(al)
            bayes_table[name]['ep'].append(ep)
            row += f" acc={a_mc*100:5.2f}%  ep={ep:.3f}     "
        print(row)

    np.save(os.path.join(os.path.dirname(__file__), "noise_sweep.npy"),
            dict(sigmas=list(sigmas), acc=acc_table, bayes=bayes_table))
    print("\nSaved noise_sweep.npy")


if __name__ == "__main__":
    main()
