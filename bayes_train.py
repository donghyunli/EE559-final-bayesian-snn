import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from bayes_network import BayesianSpikingNet
from train import softmax, cross_entropy, Adam, load_mnist


def mc_predict(net, x, n_samples=20):
    """
    MC inference: average softmax over n_samples weight draws.
    Returns:
        mean_probs:    [B, 10]   averaged predictive distribution
        pred_entropy:  [B]       H[mean] -- total predictive uncertainty
        aleatoric:     [B]       E[H[p_m]] -- expected entropy across samples
        epistemic:     [B]       pred_entropy - aleatoric -- model uncertainty
    """
    probs_acc = None
    ent_acc = None
    for m in range(n_samples):
        logits, _ = net.forward(x, sample=True)
        p = softmax(logits)                                  # [B, 10]
        if probs_acc is None:
            probs_acc = np.zeros_like(p)
            ent_acc = np.zeros(p.shape[0], dtype=np.float32)
        probs_acc += p
        ent_acc += -(p * np.log(p + 1e-8)).sum(axis=1)
    mean_probs = probs_acc / n_samples
    aleatoric = ent_acc / n_samples
    pred_entropy = -(mean_probs * np.log(mean_probs + 1e-8)).sum(axis=1)
    epistemic = pred_entropy - aleatoric
    return mean_probs, pred_entropy, aleatoric, epistemic


def train(T=8, epochs=5, batch_size=128, lr=1e-3, tau=0.5, v_th=1.0,
          prior_sigma=1.0, rho_init=-5.0,
          kl_anneal_epochs=2, mc_samples_eval=10, seed=42):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    print("Loading MNIST...")
    X_train, y_train, X_test, y_test = load_mnist()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    net = BayesianSpikingNet(T=T, tau=tau, v_th=v_th,
                             prior_sigma=prior_sigma, rho_init=rho_init)
    opt = Adam(lr=lr)

    n_train = X_train.shape[0]
    n_batches = int(np.ceil(n_train / batch_size))

    history = {"train_nll": [], "train_kl": [], "train_acc": [],
               "test_acc_mean": [], "test_acc_mc": [],
               "mean_pred_entropy": [], "mean_epistemic": []}

    for epoch in range(1, epochs + 1):
        # KL annealing: ramp from 0 to 1 over the first kl_anneal_epochs
        anneal = min(1.0, epoch / max(1, kl_anneal_epochs))
        # Per-minibatch KL weight: total contribution per epoch ~ anneal * KL
        kl_weight_per_batch = anneal / n_batches

        idx = np.random.permutation(n_train)
        X_train, y_train = X_train[idx], y_train[idx]

        epoch_nll, epoch_correct = 0.0, 0
        epoch_kl = 0.0

        for start in range(0, n_train, batch_size):
            xb = X_train[start:start + batch_size]
            yb = y_train[start:start + batch_size]

            logits, _ = net.forward(xb, sample=True)
            nll, d_logits = cross_entropy(logits, yb)

            net.zero_grad()
            net.backward(d_logits)                       # data-loss grads
            net.add_kl_gradients(kl_weight_per_batch)    # + analytic KL grads
            opt.step(net.params_and_grads())

            preds = logits.argmax(axis=1)
            epoch_correct += (preds == yb).sum()
            epoch_nll += nll * xb.shape[0]

        epoch_kl = net.kl()  # snapshot at end of epoch

        # ---- evaluation ----
        # (a) deterministic eval using posterior means
        test_correct_mean = 0
        for start in range(0, X_test.shape[0], batch_size):
            xb = X_test[start:start + batch_size]
            yb = y_test[start:start + batch_size]
            logits, _ = net.forward(xb, sample=False)
            test_correct_mean += (logits.argmax(1) == yb).sum()

        # (b) MC eval (averaged predictive distribution) on a subset for speed
        n_eval_subset = 2000
        idx_eval = rng.choice(X_test.shape[0], size=n_eval_subset, replace=False)
        mc_correct = 0
        ent_acc, epi_acc = 0.0, 0.0
        for start in range(0, n_eval_subset, batch_size):
            sl = idx_eval[start:start + batch_size]
            xb = X_test[sl]; yb = y_test[sl]
            mean_p, pe, al, ep = mc_predict(net, xb, n_samples=mc_samples_eval)
            mc_correct += (mean_p.argmax(1) == yb).sum()
            ent_acc += pe.sum(); epi_acc += ep.sum()

        train_nll = epoch_nll / n_train
        train_acc = epoch_correct / n_train
        test_acc_mean = test_correct_mean / X_test.shape[0]
        test_acc_mc = mc_correct / n_eval_subset
        mean_pred_entropy = ent_acc / n_eval_subset
        mean_epistemic = epi_acc / n_eval_subset

        history["train_nll"].append(train_nll)
        history["train_kl"].append(epoch_kl)
        history["train_acc"].append(train_acc)
        history["test_acc_mean"].append(test_acc_mean)
        history["test_acc_mc"].append(test_acc_mc)
        history["mean_pred_entropy"].append(mean_pred_entropy)
        history["mean_epistemic"].append(mean_epistemic)

        print(f"Epoch {epoch:02d}/{epochs} | "
              f"NLL: {train_nll:.4f} | KL: {epoch_kl:.1f} (anneal={anneal:.2f}) | "
              f"Train: {train_acc*100:.2f}% | "
              f"Test mean: {test_acc_mean*100:.2f}% | "
              f"Test MC({mc_samples_eval}): {test_acc_mc*100:.2f}% | "
              f"H[p̄]: {mean_pred_entropy:.3f} | epist: {mean_epistemic:.3f}")

    return net, history


def save_weights(net, path):
    np.savez(path,
             fc1_W_mu=net.fc1.W_mu, fc1_W_rho=net.fc1.W_rho,
             fc1_b_mu=net.fc1.b_mu, fc1_b_rho=net.fc1.b_rho,
             fc2_W_mu=net.fc2.W_mu, fc2_W_rho=net.fc2.W_rho,
             fc2_b_mu=net.fc2.b_mu, fc2_b_rho=net.fc2.b_rho,
             fc3_W_mu=net.fc3.W_mu, fc3_W_rho=net.fc3.W_rho,
             fc3_b_mu=net.fc3.b_mu, fc3_b_rho=net.fc3.b_rho,
             T=net.T)


def load_weights(net, path):
    z = np.load(path)
    net.fc1.W_mu[:] = z['fc1_W_mu']; net.fc1.W_rho[:] = z['fc1_W_rho']
    net.fc1.b_mu[:] = z['fc1_b_mu']; net.fc1.b_rho[:] = z['fc1_b_rho']
    net.fc2.W_mu[:] = z['fc2_W_mu']; net.fc2.W_rho[:] = z['fc2_W_rho']
    net.fc2.b_mu[:] = z['fc2_b_mu']; net.fc2.b_rho[:] = z['fc2_b_rho']
    net.fc3.W_mu[:] = z['fc3_W_mu']; net.fc3.W_rho[:] = z['fc3_W_rho']
    net.fc3.b_mu[:] = z['fc3_b_mu']; net.fc3.b_rho[:] = z['fc3_b_rho']


if __name__ == "__main__":
    net, history = train(T=8, epochs=5, lr=1e-3,
                         prior_sigma=1.0, rho_init=-5.0,
                         kl_anneal_epochs=2, mc_samples_eval=10)
    here = os.path.dirname(__file__)
    np.save(os.path.join(here, "history_bayes.npy"), history)
    save_weights(net, os.path.join(here, "bayes_weights.npz"))
    print("Done.")
