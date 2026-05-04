"""
OOD uncertainty experiment for Bayesian SNN.

Compares predictive uncertainty (entropy, epistemic) on:
  - in-distribution: clean MNIST test
  - OOD-noise:       MNIST + Gaussian noise (sigma=0.5, clipped to [0,1])
  - OOD-invert:      1 - x (pixel-inverted MNIST, looks like white-on-black)
  - OOD-rot:         90-deg rotated MNIST
  - OOD-uniform:     pure U(0,1) noise images (no digit at all)

For each subset we report:
  - mean predictive entropy H[p̄]    (total predictive uncertainty)
  - mean aleatoric  E[H[p_m]]        (data noise component)
  - mean epistemic  H[p̄] - E[H[p_m]] (model uncertainty -- the Bayesian-specific signal)
  - mean max softmax probability     (deterministic-baseline-comparable confidence)

A well-calibrated Bayesian model should show HIGHER epistemic on OOD than ID.
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from bayes_network import BayesianSpikingNet
from bayes_train import load_weights, mc_predict
from train import load_mnist


def make_ood_sets(X_test, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(X_test.shape[0], size=n, replace=False)
    base = X_test[idx].astype(np.float32)

    noisy = np.clip(base + rng.normal(0, 0.5, size=base.shape).astype(np.float32), 0, 1)
    inverted = 1.0 - base

    # rotate 90 deg: reshape to 28x28, rotate, flatten
    rot = np.rot90(base.reshape(-1, 28, 28), k=1, axes=(1, 2)).reshape(-1, 784)

    uniform = rng.uniform(0, 1, size=base.shape).astype(np.float32)

    return {
        'ID (clean MNIST)':  base,
        'OOD-noise (σ=0.5)': noisy,
        'OOD-invert (1-x)':  inverted,
        'OOD-rot90':         rot,
        'OOD-uniform':       uniform,
    }


def evaluate_set(net, X, batch_size=128, mc_samples=20):
    n = X.shape[0]
    pe_acc, al_acc, ep_acc = 0.0, 0.0, 0.0
    maxp_acc = 0.0
    for s in range(0, n, batch_size):
        xb = X[s:s + batch_size]
        mean_p, pe, al, ep = mc_predict(net, xb, n_samples=mc_samples)
        pe_acc += pe.sum()
        al_acc += al.sum()
        ep_acc += ep.sum()
        maxp_acc += mean_p.max(axis=1).sum()
    return dict(pred_entropy=pe_acc / n,
                aleatoric=al_acc / n,
                epistemic=ep_acc / n,
                mean_maxp=maxp_acc / n)


def main(weights_path=None, n_per_set=2000, mc_samples=20, T=8):
    here = os.path.dirname(__file__)
    if weights_path is None:
        weights_path = os.path.join(here, "bayes_weights.npz")
    if not os.path.exists(weights_path):
        print(f"Weights not found at {weights_path}. Train first via bayes_train.py.")
        return

    print(f"Loading weights from {weights_path}")
    net = BayesianSpikingNet(T=T)
    load_weights(net, weights_path)

    _, _, X_test, y_test = load_mnist()

    sets = make_ood_sets(X_test, n=n_per_set)

    print(f"\nMC samples per input: {mc_samples}")
    print(f"Examples per set: {n_per_set}\n")
    print(f"{'Set':<22} {'H[p̄]':>8} {'aleat':>8} {'epist':>8} {'maxP':>8}")
    print("-" * 60)
    results = {}
    for name, X in sets.items():
        r = evaluate_set(net, X, mc_samples=mc_samples)
        results[name] = r
        print(f"{name:<22} {r['pred_entropy']:>8.3f} {r['aleatoric']:>8.3f} "
              f"{r['epistemic']:>8.3f} {r['mean_maxp']:>8.3f}")

    # save raw numbers for the report
    np.save(os.path.join(here, "ood_results.npy"), results)

    print("\nInterpretation:")
    id_ep = results['ID (clean MNIST)']['epistemic']
    for name, r in results.items():
        if name.startswith('OOD'):
            ratio = r['epistemic'] / max(id_ep, 1e-8)
            print(f"  {name}: epistemic = {ratio:.1f}× ID")


if __name__ == "__main__":
    main()
