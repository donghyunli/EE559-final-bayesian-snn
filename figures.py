"""
Generate all figures for the final report.

Figures produced (PNG @ 200 dpi):
  fig_training_curves.png  - train/test accuracy per epoch, 6 models in a 2x3 grid
  fig_noise_robustness.png - accuracy vs Gaussian noise sigma, all 6 models
  fig_pareto.png           - energy/inference vs test accuracy, 6 models
  fig_ood_uncertainty.png  - epistemic uncertainty histograms, ID vs OOD types,
                             two side-by-side panels (Bayes-SNN, Bayes+MDN-SNN)
  fig_spike_raster.png     - example digit + spike raster of L1, L2 + membrane V
  fig_mdn_components.png   - mean mixing weight pi per class (10 x K) heatmap
  fig_confusion.png        - confusion matrix for headline model (Bayes+MDN-SNN, MC)

Run:  python figures.py
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
HERE = os.path.dirname(__file__)


# ---------------- Fig 1: training curves ----------------
def fig_training_curves():
    items = [
        ('Det-ANN',       'history_ann.npy',            'train_acc', 'test_acc',      None),
        ('Bayes-ANN',     'history_bayes_ann.npy',      'train_acc', 'test_acc_mean', 'test_acc_mc'),
        ('Det-SNN',       'history.npy',                'train_acc', 'test_acc',      None),
        ('Bayes-SNN',     'history_bayes.npy',          'train_acc', 'test_acc_mean', 'test_acc_mc'),
        ('MDN-SNN',       'history_mdn_snn.npy',        'train_acc', 'test_acc',      None),
        ('Bayes+MDN-SNN', 'history_bayes_mdn_snn.npy',  'train_acc', 'test_acc_mean', 'test_acc_mc'),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharey=True)
    for ax, (name, fn, k_tr, k_te, k_mc) in zip(axes.ravel(), items):
        h = np.load(os.path.join(HERE, fn), allow_pickle=True).item()
        ep = np.arange(1, len(h[k_tr]) + 1)
        ax.plot(ep, np.array(h[k_tr]) * 100, 'o-', label='train', color='C0')
        ax.plot(ep, np.array(h[k_te]) * 100, 's-', label='test (mean)', color='C1')
        if k_mc and k_mc in h:
            ax.plot(ep, np.array(h[k_mc]) * 100, '^--', label='test (MC-10)', color='C2')
        ax.set_title(name, fontsize=11)
        ax.set_xlabel('epoch'); ax.grid(True, alpha=0.3)
        ax.set_ylim(88, 100)
        ax.legend(fontsize=8, loc='lower right')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].set_ylabel('Accuracy (%)')
    plt.tight_layout()
    out = os.path.join(HERE, 'fig_training_curves.png')
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  wrote {out}")


# ---------------- Fig 2: noise robustness ----------------
def fig_noise_robustness():
    d = np.load(os.path.join(HERE, 'noise_sweep.npy'), allow_pickle=True).item()
    sig = np.array(d['sigmas'])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {'Det-ANN':'C0','Bayes-ANN':'C1','Det-SNN':'C2','Bayes-SNN':'C3','MDN-SNN':'C4','Bayes+MDN-SNN':'C5'}
    markers = {'Det-ANN':'o','Bayes-ANN':'s','Det-SNN':'^','Bayes-SNN':'D','MDN-SNN':'v','Bayes+MDN-SNN':'P'}
    for name, accs in d['acc'].items():
        ax1.plot(sig, np.array(accs) * 100, marker=markers[name], color=colors[name], label=name, linewidth=1.6, markersize=6)
    ax1.set_xlabel(r'Gaussian input noise $\sigma$')
    ax1.set_ylabel('Test accuracy (%)')
    ax1.set_title('Accuracy degradation under input noise')
    ax1.grid(True, alpha=0.3); ax1.legend(fontsize=9, loc='lower left')

    # Bayesian-only: epistemic uncertainty grows with sigma
    for name, b in d['bayes'].items():
        ax2.plot(sig, b['ep'], marker=markers[name], color=colors[name], label=name, linewidth=1.6, markersize=6)
    ax2.set_xlabel(r'Gaussian input noise $\sigma$')
    ax2.set_ylabel('Epistemic uncertainty (nats)')
    ax2.set_title('Epistemic uncertainty grows with noise (Bayesian models)')
    ax2.grid(True, alpha=0.3); ax2.legend(fontsize=9, loc='upper left')

    plt.tight_layout()
    out = os.path.join(HERE, 'fig_noise_robustness.png')
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  wrote {out}")


# ---------------- Fig 3: Pareto plot energy vs accuracy ----------------
def fig_pareto():
    e = np.load(os.path.join(HERE, 'energy_six.npy'), allow_pickle=True).item()
    metrics = np.load(os.path.join(HERE, 'metrics_summary.npy'), allow_pickle=True).item()
    name_e = {'Det-ANN':'det_ann', 'Bayes-ANN':'bayes_ann',
              'Det-SNN':'det_snn', 'Bayes-SNN':'bayes_snn',
              'MDN-SNN':'mdn_snn', 'Bayes+MDN-SNN':'bayes_mdn_snn'}
    accs = {n: metrics[n]['acc'] for n in name_e}
    energies_pj = {n: e[name_e[n]] for n in name_e}

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    colors = {'Det-ANN':'C0','Bayes-ANN':'C1','Det-SNN':'C2','Bayes-SNN':'C3','MDN-SNN':'C4','Bayes+MDN-SNN':'C5'}
    markers = {'Det-ANN':'o','Bayes-ANN':'s','Det-SNN':'^','Bayes-SNN':'D','MDN-SNN':'v','Bayes+MDN-SNN':'P'}
    for n in name_e:
        ax.scatter(energies_pj[n] / 1e3, accs[n] * 100, s=140,
                   marker=markers[n], color=colors[n], edgecolors='k', label=n, zorder=3)
    ax.set_xscale('log')
    ax.set_xlabel('Energy / inference (nJ, log scale)')
    ax.set_ylabel('Test accuracy (%)')
    ax.set_title('Energy / accuracy Pareto plot (M = 10 MC samples for Bayesian)')
    ax.grid(True, which='both', alpha=0.3); ax.legend(fontsize=9, loc='upper right')
    ax.set_ylim(95.5, 98.2)
    # annotate each point
    for n in name_e:
        ax.annotate(n, (energies_pj[n] / 1e3, accs[n] * 100),
                    xytext=(7, -3), textcoords='offset points', fontsize=8)
    plt.tight_layout()
    out = os.path.join(HERE, 'fig_pareto.png')
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  wrote {out}")


# ---------------- Fig 4: OOD uncertainty histograms ----------------
def fig_ood_uncertainty():
    """Per-example epistemic uncertainty distribution: ID vs OOD types,
    side by side for Bayes-SNN and Bayes+MDN-SNN."""
    from train import load_mnist, softmax
    from bayes_network import BayesianSpikingNet
    from bayes_train import load_weights as load_bsnn
    from mdn_network import BayesianMDNSpikingNet
    from mdn_train import load_bayes_mdn_weights
    from mdn import mdn_predict
    from bayes_ood import make_ood_sets

    _, _, X_test, _ = load_mnist()
    sets = make_ood_sets(X_test, n=1000)

    def per_example_epi(predict_sample_fn, X, M=15, batch_size=128):
        n = X.shape[0]
        epi = np.zeros(n, dtype=np.float32)
        for s in range(0, n, batch_size):
            xb = X[s:s + batch_size]
            probs = []; per_h = []
            for _ in range(M):
                p = predict_sample_fn(xb)
                probs.append(p); per_h.append(-(p * np.log(p + 1e-8)).sum(axis=1))
            mp = np.mean(probs, axis=0)
            pe = -(mp * np.log(mp + 1e-8)).sum(axis=1)
            al = np.mean(per_h, axis=0)
            epi[s:s + batch_size] = pe - al
        return epi

    bsnn = BayesianSpikingNet(T=8); load_bsnn(bsnn, os.path.join(HERE, 'bayes_weights.npz'))
    bmdn = BayesianMDNSpikingNet(T=8, K=3); load_bayes_mdn_weights(bmdn, os.path.join(HERE, 'bayes_mdn_snn_weights.npz'))

    def pf_bsnn(x):
        l, _ = bsnn.forward(x, sample=True); return softmax(l)
    def pf_bmdn(x):
        z, pi_t, _ = bmdn.forward(x, sample=True); return mdn_predict(z, pi_t)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, model_name, pf in [(axes[0], 'Bayes-SNN', pf_bsnn),
                                (axes[1], 'Bayes+MDN-SNN', pf_bmdn)]:
        for setname, X in sets.items():
            epi = per_example_epi(pf, X.astype(np.float32))
            ax.hist(epi, bins=40, alpha=0.55, label=setname, density=True)
        ax.set_title(model_name)
        ax.set_xlabel('Epistemic uncertainty per example (nats)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='upper right')
    axes[0].set_ylabel('density')
    plt.tight_layout()
    out = os.path.join(HERE, 'fig_ood_uncertainty.png')
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  wrote {out}")


# ---------------- Fig 5: spike raster + membrane potential ----------------
def fig_spike_raster():
    """Pick one test digit, run Det-SNN, plot:
       (a) input image, (b) input spike raster (subset of pixels),
       (c) L1 spike raster (subset of neurons), (d) L2 spike raster (subset),
       (e) membrane potential trace for a few L1 neurons."""
    from network import SpikingNet
    from train import load_snn_weights, load_mnist
    _, _, X_test, y_test = load_mnist()

    np.random.seed(7)
    # pick a clean '7'
    idx7 = np.where(y_test == 7)[0][3]
    x = X_test[idx7:idx7+1]

    net = SpikingNet(T=16)  # use T=16 for nicer raster; trained at T=8 but forward works
    load_snn_weights(net, os.path.join(HERE, 'snn_weights.npz'))
    logits, sp = net.forward(x)
    # spike trains: s0 [T,B,784], s1 [T,B,256], s2 [T,B,128]
    s0 = sp['s0'][:, 0, :]   # [T, 784]
    s1 = sp['s1'][:, 0, :]
    s2 = sp['s2'][:, 0, :]
    # membrane potential traces: take from net.lif1.v_history (list of [B,N], length T+1)
    Vs = np.stack(net.lif1.v_history, axis=0)[:, 0, :]  # [T+1, 256]

    fig = plt.figure(figsize=(11, 5.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1.2, 1.2, 1.2])

    ax_img = fig.add_subplot(gs[:, 0])
    ax_img.imshow(x.reshape(28, 28), cmap='gray_r')
    ax_img.set_title(f'Input digit (label = {y_test[idx7]})')
    ax_img.axis('off')

    # rasters: pick subset of neurons (most active)
    def raster(ax, S, k=80, title=''):
        rate = S.mean(axis=0)
        order = np.argsort(-rate)[:k]
        rs = S[:, order]
        # plot spike events as dots
        T_ = rs.shape[0]
        ts, ns = np.where(rs > 0)
        ax.scatter(ts, ns, s=4, color='black')
        ax.set_xlim(-0.5, T_ - 0.5); ax.set_ylim(-0.5, k - 0.5)
        ax.set_xlabel('timestep')
        ax.set_ylabel('neuron (sorted by rate)')
        ax.set_title(title)
        ax.invert_yaxis()

    raster(fig.add_subplot(gs[0, 1]), s0, k=80, title='Input spikes (top-80 pixels)')
    raster(fig.add_subplot(gs[0, 2]), s1, k=80, title='L1 spikes (top-80 neurons)')
    raster(fig.add_subplot(gs[0, 3]), s2, k=80, title='L2 spikes (top-80 neurons)')

    # membrane V before reset (reset_V is always 0 for spiking neurons; V_before is informative)
    # V_before[t] = v_after[t+1] + spike[t]*v_th  (reverses the soft reset; matches BPTT bookkeeping)
    Vs_after = Vs[1:]                               # [T, 256]  V after reset at each timestep
    V_before = Vs_after + s1 * net.lif1.v_th        # [T, 256]
    # pick neurons with intermediate firing rate (~0.3-0.7) so V evolution is most visible
    rates = s1.mean(axis=0)
    interesting = np.where((rates > 0.2) & (rates < 0.7))[0]
    if len(interesting) >= 6:
        nidx = interesting[:6]
    else:
        nidx = np.argsort(-rates)[:6]
    ax_v = fig.add_subplot(gs[1, 1:])
    t_axis = np.arange(1, V_before.shape[0] + 1)
    for n in nidx:
        ax_v.plot(t_axis, V_before[:, n], marker='o', markersize=3, linewidth=1.2,
                  label=f'n={n} (FR={rates[n]:.2f})')
    ax_v.axhline(net.lif1.v_th, color='red', linestyle='--', alpha=0.7, label=r'$V_\mathrm{th}=1$')
    ax_v.set_xlabel('timestep')
    ax_v.set_ylabel('V before reset')
    ax_v.set_title('L1 membrane potential before reset (6 mid-rate neurons; '
                   'crosses $V_{\\mathrm{th}}$ on spike, drops to 0 after)')
    ax_v.grid(True, alpha=0.3); ax_v.legend(fontsize=8, ncol=4, loc='upper right')

    plt.tight_layout()
    out = os.path.join(HERE, 'fig_spike_raster.png')
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  wrote {out}")


# ---------------- Fig 6: MDN component pi per class ----------------
def fig_mdn_components():
    from mdn_network import MDNSpikingNet, BayesianMDNSpikingNet
    from mdn_train import load_mdn_weights, load_bayes_mdn_weights
    from mdn import softmax_axis
    from train import load_mnist
    _, _, X_test, y_test = load_mnist()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))

    def plot_for(net, ax, title, sample=False):
        K = net.K
        per_class = {c: [] for c in range(10)}
        for s in range(0, 5000, 256):
            xb = X_test[s:s+256]; yb = y_test[s:s+256]
            if sample:
                _, pi_t, _ = net.forward(xb, sample=False)
            else:
                _, pi_t, _ = net.forward(xb)
            pi = softmax_axis(pi_t, axis=1)
            for b in range(xb.shape[0]):
                per_class[int(yb[b])].append(pi[b])
        mat = np.stack([np.mean(per_class[c], axis=0) for c in range(10)])  # [10, K]
        im = ax.imshow(mat, aspect='auto', cmap='viridis', vmin=0, vmax=1)
        ax.set_xticks(range(K), [f'C{k+1}' for k in range(K)])
        ax.set_yticks(range(10), [str(c) for c in range(10)])
        ax.set_xlabel('mixture component')
        ax.set_ylabel('digit class')
        ax.set_title(title)
        for c in range(10):
            for k in range(K):
                ax.text(k, c, f'{mat[c,k]:.2f}',
                        ha='center', va='center',
                        color='white' if mat[c,k] < 0.5 else 'black', fontsize=8)
        return im

    mdn = MDNSpikingNet(T=8, K=3); load_mdn_weights(mdn, os.path.join(HERE, 'mdn_snn_weights.npz'))
    plot_for(mdn, axes[0], 'MDN-SNN: mean π per class')

    bmdn = BayesianMDNSpikingNet(T=8, K=3); load_bayes_mdn_weights(bmdn, os.path.join(HERE, 'bayes_mdn_snn_weights.npz'))
    plot_for(bmdn, axes[1], 'Bayes+MDN-SNN: mean π per class (posterior mean)', sample=True)

    plt.tight_layout()
    out = os.path.join(HERE, 'fig_mdn_components.png')
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  wrote {out}")


# ---------------- Fig 7: confusion matrix ----------------
def fig_confusion():
    from models_registry import load_all
    from train import load_mnist
    from metrics import confusion_matrix
    _, _, X_test, y_test = load_mnist()
    models = load_all()
    name = 'Bayes+MDN-SNN'
    M = 10
    n = X_test.shape[0]; bs = 256
    preds = np.empty(n, dtype=np.int64)
    fn = models[name]['predict_mc']
    for s in range(0, n, bs):
        xb = X_test[s:s+bs]
        preds[s:s+bs] = fn(xb, M).argmax(1)
    cm = confusion_matrix(y_test, preds)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel('predicted class'); ax.set_ylabel('true class')
    ax.set_title(f'{name} (MC-{M}) confusion matrix (row-normalized)')
    for i in range(10):
        for j in range(10):
            v = cm_norm[i, j]
            if v > 0.005:
                ax.text(j, i, f'{v:.2f}',
                        ha='center', va='center',
                        color='white' if v > 0.5 else 'black', fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    out = os.path.join(HERE, 'fig_confusion.png')
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  wrote {out}")


if __name__ == "__main__":
    print("Generating figures...")
    fig_training_curves()
    fig_noise_robustness()
    fig_pareto()
    fig_spike_raster()
    fig_mdn_components()
    fig_confusion()
    fig_ood_uncertainty()  # slowest (runs MC forwards) -- last
    print("Done.")
