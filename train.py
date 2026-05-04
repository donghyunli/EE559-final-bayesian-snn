import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from network import SpikingNet


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy(logits, labels):
    probs = softmax(logits)
    B = logits.shape[0]
    loss = -np.log(probs[np.arange(B), labels] + 1e-8).mean()
    d = probs.copy()
    d[np.arange(B), labels] -= 1
    d /= B
    return loss, d


class Adam:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr; self.b1 = beta1; self.b2 = beta2; self.eps = eps
        self.m = {}; self.v = {}; self.t = 0

    def step(self, params_grads):
        self.t += 1
        for i, (p, g) in enumerate(params_grads):
            if i not in self.m:
                self.m[i] = np.zeros_like(p)
                self.v[i] = np.zeros_like(p)
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g**2
            m_hat = self.m[i] / (1 - self.b1**self.t)
            v_hat = self.v[i] / (1 - self.b2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def load_mnist():
    base = os.path.join(os.path.dirname(__file__), "data")
    X_train = np.load(f"{base}/X_train.npy")
    y_train = np.load(f"{base}/y_train.npy")
    X_test  = np.load(f"{base}/X_test.npy")
    y_test  = np.load(f"{base}/y_test.npy")
    return X_train, y_train, X_test, y_test


def train(T=8, epochs=15, batch_size=128, lr=1e-3, tau=0.5, v_th=1.0):
    print("Loading MNIST...")
    X_train, y_train, X_test, y_test = load_mnist()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    net = SpikingNet(T=T, tau=tau, v_th=v_th)
    opt = Adam(lr=lr)

    history = {"train_loss": [], "train_acc": [], "test_acc": [], "firing_rates": []}
    n_train = X_train.shape[0]

    for epoch in range(1, epochs + 1):
        idx = np.random.permutation(n_train)
        X_train, y_train = X_train[idx], y_train[idx]

        epoch_loss, epoch_correct = 0.0, 0
        fr0_list, fr1_list, fr2_list = [], [], []

        for start in range(0, n_train, batch_size):
            xb = X_train[start:start+batch_size]
            yb = y_train[start:start+batch_size]

            logits, spikes = net.forward(xb)
            loss, d_logits = cross_entropy(logits, yb)

            net.zero_grad()
            net.backward(d_logits)
            opt.step(net.params_and_grads())

            preds = logits.argmax(axis=1)
            epoch_correct += (preds == yb).sum()
            epoch_loss    += loss * xb.shape[0]
            fr0_list.append(spikes['s0'].mean())
            fr1_list.append(spikes['s1'].mean())
            fr2_list.append(spikes['s2'].mean())

        test_correct = 0
        for start in range(0, X_test.shape[0], batch_size):
            xb = X_test[start:start+batch_size]
            yb = y_test[start:start+batch_size]
            logits, _ = net.forward(xb)
            test_correct += (logits.argmax(1) == yb).sum()

        train_loss = epoch_loss / n_train
        train_acc  = epoch_correct / n_train
        test_acc   = test_correct / X_test.shape[0]
        fr = (np.mean(fr0_list), np.mean(fr1_list), np.mean(fr2_list))

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)
        history["firing_rates"].append(fr)

        print(f"Epoch {epoch:02d}/{epochs} | "
              f"Loss: {train_loss:.4f} | "
              f"Train: {train_acc*100:.2f}% | "
              f"Test: {test_acc*100:.2f}% | "
              f"FR [in,L1,L2]: [{fr[0]:.3f}, {fr[1]:.3f}, {fr[2]:.3f}]")

    return net, history


def save_snn_weights(net, path):
    np.savez(path,
             fc1_W=net.fc1.W, fc1_b=net.fc1.b,
             fc2_W=net.fc2.W, fc2_b=net.fc2.b,
             fc3_W=net.fc3.W, fc3_b=net.fc3.b)


def load_snn_weights(net, path):
    z = np.load(path)
    net.fc1.W[:] = z['fc1_W']; net.fc1.b[:] = z['fc1_b']
    net.fc2.W[:] = z['fc2_W']; net.fc2.b[:] = z['fc2_b']
    net.fc3.W[:] = z['fc3_W']; net.fc3.b[:] = z['fc3_b']


if __name__ == "__main__":
    np.random.seed(42)
    net, history = train(T=8, epochs=5, lr=1e-3)   # 5 epochs for quick check
    here = os.path.dirname(__file__)
    np.save(os.path.join(here, "history.npy"), history)
    save_snn_weights(net, os.path.join(here, "snn_weights.npz"))
    print("Done.")
