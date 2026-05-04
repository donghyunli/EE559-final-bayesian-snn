"""
Training loops for MDN-SNN and Bayesian-MDN-SNN.

For Bayesian+MDN inference we report two MC modes:
  - mean weights: deterministic eval using posterior means (one mixture forward)
  - MC: M weight samples; predictive p(y|x) = (1/M) Σ_m mixture_m(y|x)
    Uncertainty decomposition (3-way):
      total predictive entropy: H[p̄]
      within-MC aleatoric: E_W[H[mixture_W]]
      epistemic = total - aleatoric
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from mdn_network import MDNSpikingNet, BayesianMDNSpikingNet
from mdn import mdn_loss, mdn_predict
from train import Adam, load_mnist


def mdn_mc_predict(net, x, n_samples=10):
    """For BayesianMDN: average mixture distribution over n_samples weight draws."""
    probs_acc = None
    ent_acc = None
    for _ in range(n_samples):
        z, pi_t, _ = net.forward(x, sample=True)
        p = mdn_predict(z, pi_t)                              # [B, n_cls]
        if probs_acc is None:
            probs_acc = np.zeros_like(p)
            ent_acc = np.zeros(p.shape[0], dtype=np.float32)
        probs_acc += p
        ent_acc += -(p * np.log(p + 1e-8)).sum(axis=1)
    mean_p = probs_acc / n_samples
    aleat = ent_acc / n_samples                               # E_W[H[mixture_W]]
    pe = -(mean_p * np.log(mean_p + 1e-8)).sum(axis=1)        # H[p̄]
    return mean_p, pe, aleat, pe - aleat


def train_mdn_snn(T=8, epochs=5, batch_size=128, lr=1e-3, K=3,
                  tau=0.5, v_th=1.0, seed=42):
    np.random.seed(seed)
    print(f"=== MDN-SNN (deterministic, K={K}) ===")
    X_train, y_train, X_test, y_test = load_mnist()
    net = MDNSpikingNet(T=T, K=K, tau=tau, v_th=v_th)
    opt = Adam(lr=lr)
    n_train = X_train.shape[0]
    history = {'train_nll': [], 'train_acc': [], 'test_acc': [],
               'firing_rates': []}
    for epoch in range(1, epochs + 1):
        idx = np.random.permutation(n_train)
        X_train, y_train = X_train[idx], y_train[idx]
        nll_acc, correct = 0.0, 0
        fr0, fr1, fr2 = [], [], []
        for s in range(0, n_train, batch_size):
            xb = X_train[s:s+batch_size]; yb = y_train[s:s+batch_size]
            z, pi_t, sp = net.forward(xb)
            nll, dz, dpi = mdn_loss(z, pi_t, yb)
            net.zero_grad(); net.backward(dz, dpi); opt.step(net.params_and_grads())
            p = mdn_predict(z, pi_t)
            correct += (p.argmax(1) == yb).sum()
            nll_acc += nll * xb.shape[0]
            fr0.append(sp['s0'].mean()); fr1.append(sp['s1'].mean()); fr2.append(sp['s2'].mean())
        # eval
        tc = 0
        for s in range(0, X_test.shape[0], batch_size):
            xb = X_test[s:s+batch_size]; yb = y_test[s:s+batch_size]
            z, pi_t, _ = net.forward(xb)
            tc += (mdn_predict(z, pi_t).argmax(1) == yb).sum()
        train_nll = nll_acc / n_train
        train_acc = correct / n_train
        test_acc = tc / X_test.shape[0]
        rates = (float(np.mean(fr0)), float(np.mean(fr1)), float(np.mean(fr2)))
        history['train_nll'].append(train_nll)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['firing_rates'].append(rates)
        print(f"Epoch {epoch:02d}/{epochs} | NLL: {train_nll:.4f} | "
              f"Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}% | "
              f"FR [in,L1,L2]: [{rates[0]:.3f}, {rates[1]:.3f}, {rates[2]:.3f}]")
    return net, history


def train_bayes_mdn_snn(T=8, epochs=5, batch_size=128, lr=1e-3, K=3,
                        tau=0.5, v_th=1.0, prior_sigma=1.0, rho_init=-5.0,
                        kl_anneal_epochs=2, mc_samples_eval=10, seed=42):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    print(f"=== Bayesian-MDN-SNN (BBB + MoS, K={K}) ===")
    X_train, y_train, X_test, y_test = load_mnist()
    net = BayesianMDNSpikingNet(T=T, K=K, tau=tau, v_th=v_th,
                                prior_sigma=prior_sigma, rho_init=rho_init)
    opt = Adam(lr=lr)
    n_train = X_train.shape[0]
    n_batches = int(np.ceil(n_train / batch_size))
    history = {'train_nll': [], 'train_kl': [], 'train_acc': [],
               'test_acc_mean': [], 'test_acc_mc': [],
               'mean_pred_entropy': [], 'mean_aleatoric': [],
               'mean_epistemic': [], 'firing_rates': []}
    for epoch in range(1, epochs + 1):
        anneal = min(1.0, epoch / max(1, kl_anneal_epochs))
        kl_w = anneal / n_batches
        idx = np.random.permutation(n_train)
        X_train, y_train = X_train[idx], y_train[idx]
        nll_acc, correct = 0.0, 0
        fr0, fr1, fr2 = [], [], []
        for s in range(0, n_train, batch_size):
            xb = X_train[s:s+batch_size]; yb = y_train[s:s+batch_size]
            z, pi_t, sp = net.forward(xb, sample=True)
            nll, dz, dpi = mdn_loss(z, pi_t, yb)
            net.zero_grad(); net.backward(dz, dpi)
            net.add_kl_gradients(kl_w)
            opt.step(net.params_and_grads())
            p = mdn_predict(z, pi_t)
            correct += (p.argmax(1) == yb).sum()
            nll_acc += nll * xb.shape[0]
            fr0.append(sp['s0'].mean()); fr1.append(sp['s1'].mean()); fr2.append(sp['s2'].mean())
        kl_val = net.kl()
        # mean-weight eval
        tc_mean = 0
        for s in range(0, X_test.shape[0], batch_size):
            xb = X_test[s:s+batch_size]; yb = y_test[s:s+batch_size]
            z, pi_t, _ = net.forward(xb, sample=False)
            tc_mean += (mdn_predict(z, pi_t).argmax(1) == yb).sum()
        # MC eval on a 2k subset
        n_eval = 2000
        sub_idx = rng.choice(X_test.shape[0], size=n_eval, replace=False)
        mc_correct = 0; pe_acc = 0.0; al_acc = 0.0; ep_acc = 0.0
        for s in range(0, n_eval, batch_size):
            sl = sub_idx[s:s+batch_size]
            xb = X_test[sl]; yb = y_test[sl]
            mp, pe, al, ep = mdn_mc_predict(net, xb, n_samples=mc_samples_eval)
            mc_correct += (mp.argmax(1) == yb).sum()
            pe_acc += pe.sum(); al_acc += al.sum(); ep_acc += ep.sum()
        train_nll = nll_acc / n_train
        train_acc = correct / n_train
        test_acc_mean = tc_mean / X_test.shape[0]
        test_acc_mc = mc_correct / n_eval
        mpe = pe_acc / n_eval; mal = al_acc / n_eval; mep = ep_acc / n_eval
        rates = (float(np.mean(fr0)), float(np.mean(fr1)), float(np.mean(fr2)))
        for k, v in [('train_nll', train_nll), ('train_kl', kl_val),
                     ('train_acc', train_acc), ('test_acc_mean', test_acc_mean),
                     ('test_acc_mc', test_acc_mc),
                     ('mean_pred_entropy', mpe), ('mean_aleatoric', mal),
                     ('mean_epistemic', mep), ('firing_rates', rates)]:
            history[k].append(v)
        print(f"Epoch {epoch:02d}/{epochs} | NLL: {train_nll:.4f} | "
              f"KL: {kl_val:.1f} (anneal={anneal:.2f}) | "
              f"Train: {train_acc*100:.2f}% | "
              f"Test mean: {test_acc_mean*100:.2f}% | "
              f"Test MC({mc_samples_eval}): {test_acc_mc*100:.2f}% | "
              f"H[p̄]: {mpe:.3f}  aleat: {mal:.3f}  epist: {mep:.3f}")
    return net, history


def save_mdn_weights(net, path):
    np.savez(path, fc1_W=net.fc1.W, fc1_b=net.fc1.b,
                   fc2_W=net.fc2.W, fc2_b=net.fc2.b,
                   fc3_z_W=net.fc3_z.W, fc3_z_b=net.fc3_z.b,
                   fc3_pi_W=net.fc3_pi.W, fc3_pi_b=net.fc3_pi.b,
                   T=net.T, K=net.K)


def load_mdn_weights(net, path):
    z = np.load(path)
    for k in ['fc1', 'fc2', 'fc3_z', 'fc3_pi']:
        getattr(net, k).W[:] = z[f'{k}_W']
        getattr(net, k).b[:] = z[f'{k}_b']


def save_bayes_mdn_weights(net, path):
    d = dict(T=net.T, K=net.K)
    for name in ['fc1', 'fc2', 'fc3_z', 'fc3_pi']:
        L = getattr(net, name)
        d[f'{name}_W_mu']  = L.W_mu
        d[f'{name}_W_rho'] = L.W_rho
        d[f'{name}_b_mu']  = L.b_mu
        d[f'{name}_b_rho'] = L.b_rho
    np.savez(path, **d)


def load_bayes_mdn_weights(net, path):
    z = np.load(path)
    for name in ['fc1', 'fc2', 'fc3_z', 'fc3_pi']:
        L = getattr(net, name)
        L.W_mu[:]  = z[f'{name}_W_mu']
        L.W_rho[:] = z[f'{name}_W_rho']
        L.b_mu[:]  = z[f'{name}_b_mu']
        L.b_rho[:] = z[f'{name}_b_rho']


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    K = 3

    mdn_net, mdn_hist = train_mdn_snn(T=8, epochs=5, lr=1e-3, K=K)
    save_mdn_weights(mdn_net, os.path.join(here, "mdn_snn_weights.npz"))
    np.save(os.path.join(here, "history_mdn_snn.npy"), mdn_hist)

    bmdn_net, bmdn_hist = train_bayes_mdn_snn(T=8, epochs=5, lr=1e-3, K=K,
                                               kl_anneal_epochs=2, mc_samples_eval=10)
    save_bayes_mdn_weights(bmdn_net, os.path.join(here, "bayes_mdn_snn_weights.npz"))
    np.save(os.path.join(here, "history_bayes_mdn_snn.npy"), bmdn_hist)
    print("Done.")
