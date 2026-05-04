"""
Train the deterministic ANN baseline AND the Bayesian ANN on MNIST.
Saves both sets of weights and history files for downstream comparison.
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from ann import ANN, BayesianANN
from train import softmax, cross_entropy, Adam, load_mnist
from bayes_train import mc_predict as _mc_predict_snn  # not directly used; kept for parity


def mc_predict_ann(net, x, n_samples=20):
    """MC inference for BayesianANN (no time dimension, no spike rates)."""
    probs_acc = None
    ent_acc = None
    for _ in range(n_samples):
        logits = net.forward(x, sample=True)
        p = softmax(logits)
        if probs_acc is None:
            probs_acc = np.zeros_like(p)
            ent_acc = np.zeros(p.shape[0], dtype=np.float32)
        probs_acc += p
        ent_acc += -(p * np.log(p + 1e-8)).sum(axis=1)
    mean_p = probs_acc / n_samples
    aleat = ent_acc / n_samples
    pe = -(mean_p * np.log(mean_p + 1e-8)).sum(axis=1)
    return mean_p, pe, aleat, pe - aleat


def train_ann(epochs=5, batch_size=128, lr=1e-3, seed=42):
    np.random.seed(seed)
    print("=== Deterministic ANN ===")
    X_train, y_train, X_test, y_test = load_mnist()
    net = ANN(); opt = Adam(lr=lr)
    n_train = X_train.shape[0]
    history = {'train_loss': [], 'train_acc': [], 'test_acc': [], 'act_density': []}
    for epoch in range(1, epochs + 1):
        idx = np.random.permutation(n_train)
        X_train, y_train = X_train[idx], y_train[idx]
        loss_acc, correct = 0.0, 0
        d1_acc, d2_acc, n_batches = 0.0, 0.0, 0
        for s in range(0, n_train, batch_size):
            xb = X_train[s:s+batch_size]; yb = y_train[s:s+batch_size]
            logits = net.forward(xb)
            loss, dl = cross_entropy(logits, yb)
            net.zero_grad(); net.backward(dl); opt.step(net.params_and_grads())
            loss_acc += loss * xb.shape[0]
            correct += (logits.argmax(1) == yb).sum()
            d1_acc += net.act_density[0]; d2_acc += net.act_density[1]; n_batches += 1
        # eval
        test_correct = 0
        for s in range(0, X_test.shape[0], batch_size):
            xb = X_test[s:s+batch_size]; yb = y_test[s:s+batch_size]
            test_correct += (net.forward(xb).argmax(1) == yb).sum()
        train_loss = loss_acc / n_train
        train_acc = correct / n_train
        test_acc = test_correct / X_test.shape[0]
        density = (d1_acc / n_batches, d2_acc / n_batches)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['act_density'].append(density)
        print(f"Epoch {epoch:02d}/{epochs} | Loss: {train_loss:.4f} | "
              f"Train: {train_acc*100:.2f}% | Test: {test_acc*100:.2f}% | "
              f"Act-density [L1,L2]: [{density[0]:.3f}, {density[1]:.3f}]")
    return net, history


def train_bayes_ann(epochs=5, batch_size=128, lr=1e-3, seed=42,
                    prior_sigma=1.0, rho_init=-5.0,
                    kl_anneal_epochs=2, mc_samples_eval=10):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    print("=== Bayesian ANN (Bayes by Backprop) ===")
    X_train, y_train, X_test, y_test = load_mnist()
    net = BayesianANN(prior_sigma=prior_sigma, rho_init=rho_init)
    opt = Adam(lr=lr)
    n_train = X_train.shape[0]
    n_batches_train = int(np.ceil(n_train / batch_size))
    history = {'train_nll': [], 'train_kl': [], 'train_acc': [],
               'test_acc_mean': [], 'test_acc_mc': [],
               'mean_pred_entropy': [], 'mean_epistemic': [], 'act_density': []}
    for epoch in range(1, epochs + 1):
        anneal = min(1.0, epoch / max(1, kl_anneal_epochs))
        kl_w = anneal / n_batches_train
        idx = np.random.permutation(n_train)
        X_train, y_train = X_train[idx], y_train[idx]
        nll_acc, correct = 0.0, 0
        d1_acc, d2_acc, nb = 0.0, 0.0, 0
        for s in range(0, n_train, batch_size):
            xb = X_train[s:s+batch_size]; yb = y_train[s:s+batch_size]
            logits = net.forward(xb, sample=True)
            nll, dl = cross_entropy(logits, yb)
            net.zero_grad(); net.backward(dl); net.add_kl_gradients(kl_w)
            opt.step(net.params_and_grads())
            nll_acc += nll * xb.shape[0]
            correct += (logits.argmax(1) == yb).sum()
            d1_acc += net.act_density[0]; d2_acc += net.act_density[1]; nb += 1
        kl_val = net.kl()
        # mean-weight eval
        tc_mean = 0
        for s in range(0, X_test.shape[0], batch_size):
            xb = X_test[s:s+batch_size]; yb = y_test[s:s+batch_size]
            tc_mean += (net.forward(xb, sample=False).argmax(1) == yb).sum()
        # MC eval on a 2k subset
        n_eval = 2000
        sub_idx = rng.choice(X_test.shape[0], size=n_eval, replace=False)
        mc_correct = 0; pe_acc = 0.0; ep_acc = 0.0
        for s in range(0, n_eval, batch_size):
            sl = sub_idx[s:s+batch_size]
            xb = X_test[sl]; yb = y_test[sl]
            mp, pe, al, ep = mc_predict_ann(net, xb, n_samples=mc_samples_eval)
            mc_correct += (mp.argmax(1) == yb).sum()
            pe_acc += pe.sum(); ep_acc += ep.sum()
        train_nll = nll_acc / n_train
        train_acc = correct / n_train
        test_acc_mean = tc_mean / X_test.shape[0]
        test_acc_mc = mc_correct / n_eval
        mpe = pe_acc / n_eval; mep = ep_acc / n_eval
        density = (d1_acc / nb, d2_acc / nb)
        for k, v in [('train_nll', train_nll), ('train_kl', kl_val),
                     ('train_acc', train_acc), ('test_acc_mean', test_acc_mean),
                     ('test_acc_mc', test_acc_mc),
                     ('mean_pred_entropy', mpe), ('mean_epistemic', mep),
                     ('act_density', density)]:
            history[k].append(v)
        print(f"Epoch {epoch:02d}/{epochs} | NLL: {train_nll:.4f} | "
              f"KL: {kl_val:.1f} (anneal={anneal:.2f}) | "
              f"Train: {train_acc*100:.2f}% | "
              f"Test mean: {test_acc_mean*100:.2f}% | "
              f"Test MC({mc_samples_eval}): {test_acc_mc*100:.2f}% | "
              f"H[p̄]: {mpe:.3f} | epist: {mep:.3f}")
    return net, history


def save_ann_weights(net, path):
    np.savez(path, fc1_W=net.fc1.W, fc1_b=net.fc1.b,
                   fc2_W=net.fc2.W, fc2_b=net.fc2.b,
                   fc3_W=net.fc3.W, fc3_b=net.fc3.b)


def save_bayes_ann_weights(net, path):
    np.savez(path,
             fc1_W_mu=net.fc1.W_mu, fc1_W_rho=net.fc1.W_rho,
             fc1_b_mu=net.fc1.b_mu, fc1_b_rho=net.fc1.b_rho,
             fc2_W_mu=net.fc2.W_mu, fc2_W_rho=net.fc2.W_rho,
             fc2_b_mu=net.fc2.b_mu, fc2_b_rho=net.fc2.b_rho,
             fc3_W_mu=net.fc3.W_mu, fc3_W_rho=net.fc3.W_rho,
             fc3_b_mu=net.fc3.b_mu, fc3_b_rho=net.fc3.b_rho)


def load_bayes_ann_weights(net, path):
    z = np.load(path)
    for k in ['fc1_W_mu','fc1_W_rho','fc1_b_mu','fc1_b_rho',
              'fc2_W_mu','fc2_W_rho','fc2_b_mu','fc2_b_rho',
              'fc3_W_mu','fc3_W_rho','fc3_b_mu','fc3_b_rho']:
        layer, attr = k.split('_', 1)
        getattr(getattr(net, layer), attr)[:] = z[k]


if __name__ == "__main__":
    here = os.path.dirname(__file__)
    ann_net, ann_hist = train_ann(epochs=5, lr=1e-3)
    save_ann_weights(ann_net, os.path.join(here, "ann_weights.npz"))
    np.save(os.path.join(here, "history_ann.npy"), ann_hist)

    bann_net, bann_hist = train_bayes_ann(epochs=5, lr=1e-3,
                                          prior_sigma=1.0, rho_init=-5.0,
                                          kl_anneal_epochs=2, mc_samples_eval=10)
    save_bayes_ann_weights(bann_net, os.path.join(here, "bayes_ann_weights.npz"))
    np.save(os.path.join(here, "history_bayes_ann.npy"), bann_hist)
    print("Done.")
