"""
Theoretical energy comparison: 6 models on the iso-architecture
784 -> 256 -> 128 -> 10  (MDN variants split fc3 into K-component mixture).

  ANN, Bayes-ANN, SNN, Bayes-SNN, MDN-SNN, Bayes+MDN-SNN

Reference: Horowitz, ISSCC 2014. 45nm 32-bit FP:
    MAC : 4.6 pJ        AC : 0.9 pJ

Conventions:
  - ANN: 1 MAC per synapse per inference.
  - SNN with Poisson rate coding (Rueckauer 2017; Sengupta 2019):
        ACs_{i->i+1} = r_i * T * N_i * N_{i+1}
  - MDN head replaces fc3 with two parallel linear layers:
        fc3_z  : 128 -> K * n_cls    (per-component class logits)
        fc3_pi : 128 -> K            (mixing logits)
    Both operate on the same firing-rate input (r2), so AC count uses r2.
    Mixture combine cost: K * n_cls multiplies + (K-1)*n_cls adds per example
    (negligible vs. layer ops; reported as 'mix_combine').
  - Bayesian variants (Bayes by Backprop, Blundell 2015):
        E = M * forward + M * sampling_overhead
    Sampling overhead per parameter per MC sample: 3 MAC-equivalents
    (softplus(rho), Gaussian RNG, fused mu + sigma * eps).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

E_MAC_PJ = 4.6
E_AC_PJ  = 0.9

# Base architecture (no MDN)
LAYERS = [("fc1", 784, 256),
          ("fc2", 256, 128),
          ("fc3", 128,  10)]

N_CLS = 10
SAMPLING_OPS_PER_PARAM = 3.0


def fmt_pj(pj):
    if pj >= 1e9:  return f"{pj/1e9:.3f} mJ"
    if pj >= 1e6:  return f"{pj/1e6:.3f} uJ"
    if pj >= 1e3:  return f"{pj/1e3:.3f} nJ"
    return f"{pj:.1f} pJ"


# --------- parameter counts (weights + biases) ---------
def n_params_base():
    return sum(i * o + o for _, i, o in LAYERS)

def n_params_mdn(K):
    base = sum(i * o + o for name, i, o in LAYERS if name != 'fc3')
    head = 128 * (K * N_CLS) + (K * N_CLS) + 128 * K + K
    return base + head


# --------- deterministic energies (per inference) ---------
def ann_energy_pj():
    macs = sum(i * o for _, i, o in LAYERS)
    return macs * E_MAC_PJ, macs


def snn_energy_pj(T, r0, r1, r2):
    acs = (r0 * T * 784 * 256 +
           r1 * T * 256 * 128 +
           r2 * T * 128 *  10)
    return acs * E_AC_PJ, acs


def mdn_snn_energy_pj(K, T, r0, r1, r2):
    """SNN with split MDN head; r2 drives both fc3_z and fc3_pi."""
    acs_back = r0 * T * 784 * 256 + r1 * T * 256 * 128
    acs_z    = r2 * T * 128 * (K * N_CLS)
    acs_pi   = r2 * T * 128 * K
    acs = acs_back + acs_z + acs_pi
    # mixture combine: K * n_cls MACs (per example, single time, deterministic)
    mix_combine_pj = (K * N_CLS) * E_MAC_PJ
    return acs * E_AC_PJ + mix_combine_pj, acs, mix_combine_pj


def mdn_ann_energy_pj(K):
    macs_back = 784 * 256 + 256 * 128
    macs_head = 128 * (K * N_CLS) + 128 * K
    mix_combine = K * N_CLS
    return (macs_back + macs_head + mix_combine) * E_MAC_PJ, macs_back + macs_head + mix_combine


# --------- Bayesian energies (per MC-averaged prediction) ---------
def bayes_sampling_overhead_pj(M, n_params):
    return M * n_params * SAMPLING_OPS_PER_PARAM * E_MAC_PJ


def bayes_ann_energy_pj(M):
    fwd_pj, _ = ann_energy_pj()
    overhead = bayes_sampling_overhead_pj(M, n_params_base())
    return M * fwd_pj + overhead, M * fwd_pj, overhead


def bayes_snn_energy_pj(M, T, r0, r1, r2):
    fwd_pj, _ = snn_energy_pj(T, r0, r1, r2)
    overhead = bayes_sampling_overhead_pj(M, n_params_base())
    return M * fwd_pj + overhead, M * fwd_pj, overhead


def bayes_mdn_snn_energy_pj(K, M, T, r0, r1, r2):
    fwd_pj, _, _ = mdn_snn_energy_pj(K, T, r0, r1, r2)
    overhead = bayes_sampling_overhead_pj(M, n_params_mdn(K))
    return M * fwd_pj + overhead, M * fwd_pj, overhead


# --------- helper: measure SNN firing rates ---------
def measure_snn_rates(net, X, batch_size=256, n_eval=2000, model_kind='det_snn'):
    rng = np.random.default_rng(0)
    idx = rng.choice(X.shape[0], size=min(n_eval, X.shape[0]), replace=False)
    rates = {'s0': [], 's1': [], 's2': []}
    for s in range(0, len(idx), batch_size):
        sl = idx[s:s + batch_size]; xb = X[sl]
        if model_kind == 'det_snn':
            _, sp = net.forward(xb)
        elif model_kind == 'bayes_snn':
            _, sp = net.forward(xb, sample=True)
        elif model_kind == 'mdn_snn':
            _, _, sp = net.forward(xb)
        elif model_kind == 'bayes_mdn_snn':
            _, _, sp = net.forward(xb, sample=True)
        for k in rates:
            rates[k].append(sp[k].mean())
    return tuple(float(np.mean(rates[k])) for k in ['s0', 's1', 's2'])


# --------- 6-way report ---------
def report_six(T, K, M, rates_per_model, accs):
    """
    rates_per_model: dict name -> (r0, r1, r2)  (only SNN-side models need rates)
    accs: dict name -> test acc (or None)
    """
    print("=" * 90)
    print(f"Architecture: 784 -> 256 -> 128 -> 10   T={T}   MDN K={K}   MC samples M={M}")
    print(f"Params (base): {n_params_base():,}      Params (MDN, K={K}): {n_params_mdn(K):,}")
    print("-" * 90)

    e_ann,                  _   = ann_energy_pj()
    e_bann_tot, e_bann_f, e_bann_o = bayes_ann_energy_pj(M)

    r0,r1,r2       = rates_per_model['Det-SNN']
    br0,br1,br2    = rates_per_model['Bayes-SNN']
    mr0,mr1,mr2    = rates_per_model['MDN-SNN']
    bmr0,bmr1,bmr2 = rates_per_model['Bayes+MDN-SNN']

    e_snn,        _ = snn_energy_pj(T, r0, r1, r2)
    e_bsnn_tot, e_bsnn_f, e_bsnn_o = bayes_snn_energy_pj(M, T, br0, br1, br2)
    e_mdn_snn, _, _ = mdn_snn_energy_pj(K, T, mr0, mr1, mr2)
    e_bmdn_snn_tot, e_bmdn_snn_f, e_bmdn_snn_o = bayes_mdn_snn_energy_pj(K, M, T, bmr0, bmr1, bmr2)

    print("Firing rates per model (per neuron per timestep):")
    for name, (r0_, r1_, r2_) in rates_per_model.items():
        print(f"  {name:<18} input={r0_:.3f}  L1={r1_:.3f}  L2={r2_:.3f}")
    print("-" * 90)

    fmt_acc = lambda a: f"{a*100:.2f}%" if a is not None else "  -  "
    rows = [
        ("Det-ANN",        e_ann,            'mac'),
        ("Bayes-ANN (MC)", e_bann_tot,       f'mc M={M}, fwd={fmt_pj(e_bann_f)} samp={fmt_pj(e_bann_o)}'),
        ("Det-SNN",        e_snn,            'ac'),
        ("Bayes-SNN (MC)", e_bsnn_tot,       f'mc M={M}, fwd={fmt_pj(e_bsnn_f)} samp={fmt_pj(e_bsnn_o)}'),
        ("MDN-SNN",        e_mdn_snn,        f'ac, K={K}'),
        ("Bayes+MDN (MC)", e_bmdn_snn_tot,   f'mc M={M}, K={K}, fwd={fmt_pj(e_bmdn_snn_f)} samp={fmt_pj(e_bmdn_snn_o)}'),
    ]
    print(f"{'System':<18} {'Test Acc':>10} {'Energy / inference':>22}   detail")
    for name, e, det in rows:
        a = accs.get(name)
        print(f"{name:<18} {fmt_acc(a):>10} {fmt_pj(e):>22}   {det}")

    print("-" * 90)
    print("Pairwise ratios:")
    print(f"  SNN  / ANN                    = {e_snn / e_ann:.4f}   ({(1-e_snn/e_ann)*100:+.1f}%)")
    print(f"  MDN-SNN / Det-SNN             = {e_mdn_snn / e_snn:.4f}   (MDN head adds {((e_mdn_snn/e_snn-1)*100):+.1f}%)")
    print(f"  Bayes-SNN / Det-SNN           = {e_bsnn_tot / e_snn:.4f}   (MC*{M} cost on top of SNN)")
    print(f"  Bayes-ANN / Det-ANN           = {e_bann_tot / e_ann:.4f}   (MC*{M} cost on top of ANN)")
    print(f"  Bayes-SNN / Bayes-ANN         = {e_bsnn_tot / e_bann_tot:.4f}   (iso-uncertainty SNN advantage)")
    print(f"  Bayes+MDN / Bayes-SNN         = {e_bmdn_snn_tot / e_bsnn_tot:.4f}   (MDN head cost in Bayesian SNN)")
    print(f"  Bayes+MDN / Bayes-ANN         = {e_bmdn_snn_tot / e_bann_tot:.4f}   (full system vs Bayes-ANN)")

    # forward-only (sampling-overhead-free) ratios -- "with stochastic-synapse hardware"
    print("\nForward-only ratios (sampling overhead excluded):")
    print(f"  Bayes-SNN_fwd / Bayes-ANN_fwd = {e_bsnn_f / e_bann_f:.4f}   (intrinsic algorithmic SNN advantage)")
    print(f"  Bayes+MDN_fwd / Bayes-ANN_fwd = {e_bmdn_snn_f / e_bann_f:.4f}")
    print("=" * 90)
    return dict(
        det_ann=e_ann, bayes_ann=e_bann_tot,
        det_snn=e_snn, bayes_snn=e_bsnn_tot,
        mdn_snn=e_mdn_snn, bayes_mdn_snn=e_bmdn_snn_tot,
        bayes_snn_fwd=e_bsnn_f, bayes_mdn_snn_fwd=e_bmdn_snn_f,
        bayes_ann_fwd=e_bann_f,
    )


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    from train import load_mnist
    _, _, X_test, y_test = load_mnist()
    T, K, M = 8, 3, 10

    # ---- load all SNN variants and measure firing rates from saved weights ----
    rates = {}
    accs = {}

    from network import SpikingNet
    from train import load_snn_weights
    snn = SpikingNet(T=T); load_snn_weights(snn, os.path.join(here, "snn_weights.npz"))
    rates['Det-SNN'] = measure_snn_rates(snn, X_test, model_kind='det_snn')

    from bayes_network import BayesianSpikingNet
    from bayes_train import load_weights as load_bw
    bsnn = BayesianSpikingNet(T=T); load_bw(bsnn, os.path.join(here, "bayes_weights.npz"))
    rates['Bayes-SNN'] = measure_snn_rates(bsnn, X_test, model_kind='bayes_snn')

    from mdn_network import MDNSpikingNet, BayesianMDNSpikingNet
    from mdn_train import load_mdn_weights, load_bayes_mdn_weights
    mdn = MDNSpikingNet(T=T, K=K); load_mdn_weights(mdn, os.path.join(here, "mdn_snn_weights.npz"))
    rates['MDN-SNN'] = measure_snn_rates(mdn, X_test, model_kind='mdn_snn')

    bmdn = BayesianMDNSpikingNet(T=T, K=K)
    load_bayes_mdn_weights(bmdn, os.path.join(here, "bayes_mdn_snn_weights.npz"))
    rates['Bayes+MDN-SNN'] = measure_snn_rates(bmdn, X_test, model_kind='bayes_mdn_snn')

    # accuracies (mean prediction; quick eval)
    from models_registry import load_all
    models = load_all()
    for name, M_ in models.items():
        bs = 256; n = X_test.shape[0]; correct = 0
        for s in range(0, n, bs):
            xb = X_test[s:s+bs]; yb = y_test[s:s+bs]
            p = M_['predict_mean'](xb)
            correct += (p.argmax(1) == yb).sum()
        accs_key = name
        # remap to report_six's row labels
        if name == 'Det-ANN':       accs_key = 'Det-ANN'
        if name == 'Bayes-ANN':     accs_key = 'Bayes-ANN (MC)'
        if name == 'Det-SNN':       accs_key = 'Det-SNN'
        if name == 'Bayes-SNN':     accs_key = 'Bayes-SNN (MC)'
        if name == 'MDN-SNN':       accs_key = 'MDN-SNN'
        if name == 'Bayes+MDN-SNN': accs_key = 'Bayes+MDN (MC)'
        accs[accs_key] = float(correct / n)

    e = report_six(T, K, M, rates, accs)
    np.save(os.path.join(here, "energy_six.npy"), e)
