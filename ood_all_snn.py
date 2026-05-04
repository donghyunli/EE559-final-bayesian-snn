"""
Unified OOD uncertainty comparison across all 4 SNN variants:
  Det-SNN  |  Bayes-SNN  |  MDN-SNN  |  Bayes+MDN-SNN

Each model is run for n_samples forward passes per input (Poisson encoding
re-drawn every pass; Bayesian variants also re-draw weights). The same three
metrics are reported in all cases so the columns are directly comparable:

    H[p̄]       =  H[ (1/M) Σ_m p_m ]                       (total predictive)
    aleat (al) =  (1/M) Σ_m H[p_m]                          (within-forward)
    epist (ep) =  H[p̄] - aleat                              (between-forward)

Interpretation per model:
  Det-SNN     : ep ≈ Poisson-encoding-induced uncertainty (small but nonzero)
  Bayes-SNN   : ep grows with weight-posterior spread
  MDN-SNN     : al captures within-mixture multi-modality (no weight noise)
  Bayes+MDN   : al  = within-mixture (under each weight draw),
                ep  = between-MC weight variation (clean 3-way decomposition)

A larger ep on OOD vs ID is the Bayesian-detection signal.
A larger al on ambiguous inputs is the MDN signal.
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from train import softmax, load_mnist, load_snn_weights
from network import SpikingNet
from bayes_network import BayesianSpikingNet
from bayes_train import load_weights as load_bayes_snn_w
from mdn_network import MDNSpikingNet, BayesianMDNSpikingNet
from mdn import mdn_predict
from mdn_train import load_mdn_weights, load_bayes_mdn_weights
from bayes_ood import make_ood_sets


def _accumulate(net, x, n_samples, single_forward_fn):
    probs_acc, ent_acc = None, None
    for _ in range(n_samples):
        p = single_forward_fn(net, x)
        if probs_acc is None:
            probs_acc = np.zeros_like(p)
            ent_acc = np.zeros(p.shape[0], dtype=np.float32)
        probs_acc += p
        ent_acc += -(p * np.log(p + 1e-8)).sum(axis=1)
    mean_p = probs_acc / n_samples
    aleat = ent_acc / n_samples
    pe = -(mean_p * np.log(mean_p + 1e-8)).sum(axis=1)
    return mean_p, pe, aleat, pe - aleat


def predict_det_snn(net, x):
    logits, _ = net.forward(x)
    return softmax(logits)

def predict_bayes_snn(net, x):
    logits, _ = net.forward(x, sample=True)
    return softmax(logits)

def predict_mdn_snn(net, x):
    z, pi_t, _ = net.forward(x)
    return mdn_predict(z, pi_t)

def predict_bayes_mdn_snn(net, x):
    z, pi_t, _ = net.forward(x, sample=True)
    return mdn_predict(z, pi_t)


PRED = {
    'Det-SNN':       (SpikingNet,             load_snn_weights,        predict_det_snn,       'snn_weights.npz'),
    'Bayes-SNN':     (BayesianSpikingNet,     load_bayes_snn_w,        predict_bayes_snn,     'bayes_weights.npz'),
    'MDN-SNN':       (MDNSpikingNet,          load_mdn_weights,        predict_mdn_snn,       'mdn_snn_weights.npz'),
    'Bayes+MDN-SNN': (BayesianMDNSpikingNet,  load_bayes_mdn_weights,  predict_bayes_mdn_snn, 'bayes_mdn_snn_weights.npz'),
}


def evaluate_set(net, X, pred_fn, batch_size=128, mc_samples=20):
    n = X.shape[0]
    pe_acc, al_acc, ep_acc, mp_acc = 0.0, 0.0, 0.0, 0.0
    correct = 0
    # If we have labels, would compute acc; here we only need uncertainty stats
    for s in range(0, n, batch_size):
        xb = X[s:s + batch_size]
        mp, pe, al, ep = _accumulate(net, xb, mc_samples, pred_fn)
        pe_acc += pe.sum(); al_acc += al.sum(); ep_acc += ep.sum()
        mp_acc += mp.max(axis=1).sum()
    return dict(pe=pe_acc/n, al=al_acc/n, ep=ep_acc/n, mp=mp_acc/n)


def run(model_name, sets, mc_samples=20):
    here = os.path.dirname(__file__)
    Cls, loader, pred_fn, weight_file = PRED[model_name]
    weight_path = os.path.join(here, weight_file)
    if not os.path.exists(weight_path):
        print(f"  [SKIP] {model_name}: weights {weight_file} not found")
        return None
    # build model — use defaults consistent with training
    if model_name in ('MDN-SNN', 'Bayes+MDN-SNN'):
        net = Cls(T=8, K=3)
    else:
        net = Cls(T=8)
    loader(net, weight_path)
    out = {}
    for setname, X in sets.items():
        out[setname] = evaluate_set(net, X, pred_fn, mc_samples=mc_samples)
    id_ep = out['ID (clean MNIST)']['ep']
    id_pe = out['ID (clean MNIST)']['pe']
    for r in out.values():
        r['ratio_ep'] = r['ep'] / max(id_ep, 1e-8)
        r['ratio_pe'] = r['pe'] / max(id_pe, 1e-8)
    return out


def print_per_model(name, res):
    print(f"\n=== {name} ===")
    print(f"{'Set':<22} {'H[p̄]':>8} {'aleat':>8} {'epist':>8} {'maxP':>8} {'ep_ratio':>9} {'pe_ratio':>9}")
    print("-" * 80)
    for setname, r in res.items():
        print(f"{setname:<22} {r['pe']:>8.3f} {r['al']:>8.3f} {r['ep']:>8.3f} "
              f"{r['mp']:>8.3f} {r['ratio_ep']:>8.2f}x {r['ratio_pe']:>8.2f}x")


def print_cross_model(all_res):
    """One row per OOD set, columns are models — focus on epistemic ratio (key signal)."""
    sets = list(next(iter(all_res.values())).keys())
    models = list(all_res.keys())
    print("\n=== Cross-model: epistemic ratio (ep / ID-ep) — Bayesian detection signal ===")
    print(f"{'Set':<22}" + "".join(f"{m:>16}" for m in models))
    print("-" * (22 + 16 * len(models)))
    for s in sets:
        row = f"{s:<22}"
        for m in models:
            row += f"{all_res[m][s]['ratio_ep']:>15.2f}x"
        print(row)

    print("\n=== Cross-model: total predictive entropy H[p̄] (raw nats) ===")
    print(f"{'Set':<22}" + "".join(f"{m:>16}" for m in models))
    print("-" * (22 + 16 * len(models)))
    for s in sets:
        row = f"{s:<22}"
        for m in models:
            row += f"{all_res[m][s]['pe']:>16.3f}"
        print(row)

    print("\n=== Cross-model: aleatoric (within-forward entropy) — MDN signal ===")
    print(f"{'Set':<22}" + "".join(f"{m:>16}" for m in models))
    print("-" * (22 + 16 * len(models)))
    for s in sets:
        row = f"{s:<22}"
        for m in models:
            row += f"{all_res[m][s]['al']:>16.3f}"
        print(row)


def main(n_per_set=2000, mc_samples=20):
    here = os.path.dirname(__file__)
    _, _, X_test, _ = load_mnist()
    sets = make_ood_sets(X_test, n=n_per_set)
    print(f"MC forwards per input: {mc_samples}   examples/set: {n_per_set}")

    all_res = {}
    for name in PRED:
        res = run(name, sets, mc_samples=mc_samples)
        if res is not None:
            all_res[name] = res
            print_per_model(name, res)

    if len(all_res) >= 2:
        print_cross_model(all_res)
        np.save(os.path.join(here, "ood_all_snn.npy"), all_res)


if __name__ == "__main__":
    main()
