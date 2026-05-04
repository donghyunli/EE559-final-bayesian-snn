"""
Unified registry of trained models with a common predict(x) interface.

For Bayesian models, predict_mean uses posterior means (single forward), and
predict_mc averages M MC weight samples. Default M=10.
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from train import softmax, load_snn_weights
from network import SpikingNet
from bayes_network import BayesianSpikingNet
from bayes_train import load_weights as load_bayes_snn_w
from ann import ANN, BayesianANN
from ann_train import load_bayes_ann_weights
from mdn_network import MDNSpikingNet, BayesianMDNSpikingNet
from mdn import mdn_predict
from mdn_train import load_mdn_weights, load_bayes_mdn_weights

HERE = os.path.dirname(__file__)


def _load_ann(net):
    z = np.load(os.path.join(HERE, 'ann_weights.npz'))
    net.fc1.W[:] = z['fc1_W']; net.fc1.b[:] = z['fc1_b']
    net.fc2.W[:] = z['fc2_W']; net.fc2.b[:] = z['fc2_b']
    net.fc3.W[:] = z['fc3_W']; net.fc3.b[:] = z['fc3_b']


def predict_det_ann(net, x):
    return softmax(net.forward(x))

def predict_det_snn(net, x):
    logits, _ = net.forward(x)
    return softmax(logits)

def predict_mdn_snn(net, x):
    z, pi_t, _ = net.forward(x)
    return mdn_predict(z, pi_t)

def predict_bayes_ann(net, x, sample=False):
    return softmax(net.forward(x, sample=sample))

def predict_bayes_snn(net, x, sample=False):
    logits, _ = net.forward(x, sample=sample)
    return softmax(logits)

def predict_bayes_mdn_snn(net, x, sample=False):
    z, pi_t, _ = net.forward(x, sample=sample)
    return mdn_predict(z, pi_t)


def mc_average(predict_sampled_fn, net, x, M=10):
    """Average predict over M stochastic forwards."""
    p_acc = None
    for _ in range(M):
        p = predict_sampled_fn(net, x, sample=True)
        if p_acc is None:
            p_acc = np.zeros_like(p)
        p_acc += p
    return p_acc / M


def load_all():
    """Returns dict: name -> dict(net, predict_mean, predict_mc).
       predict_mean takes (x) and returns probs.
       predict_mc takes (x, M) and returns MC-averaged probs.
       Models that lack a 'mean' mode (Det-*, MDN-*) define both as the same callable."""
    out = {}

    # Det-ANN
    ann = ANN(); _load_ann(ann)
    out['Det-ANN'] = dict(
        net=ann,
        predict_mean=lambda x, n=ann: predict_det_ann(n, x),
        predict_mc=lambda x, M=10, n=ann: predict_det_ann(n, x))

    # Bayes-ANN
    bann = BayesianANN()
    load_bayes_ann_weights(bann, os.path.join(HERE, 'bayes_ann_weights.npz'))
    out['Bayes-ANN'] = dict(
        net=bann,
        predict_mean=lambda x, n=bann: predict_bayes_ann(n, x, sample=False),
        predict_mc=lambda x, M=10, n=bann: mc_average(predict_bayes_ann, n, x, M))

    # Det-SNN
    snn = SpikingNet(T=8); load_snn_weights(snn, os.path.join(HERE, 'snn_weights.npz'))
    out['Det-SNN'] = dict(
        net=snn,
        predict_mean=lambda x, n=snn: predict_det_snn(n, x),
        predict_mc=lambda x, M=10, n=snn: mc_average(
            lambda nn, xx, sample=True: predict_det_snn(nn, xx), n, x, M))

    # Bayes-SNN
    bsnn = BayesianSpikingNet(T=8)
    load_bayes_snn_w(bsnn, os.path.join(HERE, 'bayes_weights.npz'))
    out['Bayes-SNN'] = dict(
        net=bsnn,
        predict_mean=lambda x, n=bsnn: predict_bayes_snn(n, x, sample=False),
        predict_mc=lambda x, M=10, n=bsnn: mc_average(predict_bayes_snn, n, x, M))

    # MDN-SNN
    mdn = MDNSpikingNet(T=8, K=3)
    load_mdn_weights(mdn, os.path.join(HERE, 'mdn_snn_weights.npz'))
    out['MDN-SNN'] = dict(
        net=mdn,
        predict_mean=lambda x, n=mdn: predict_mdn_snn(n, x),
        predict_mc=lambda x, M=10, n=mdn: mc_average(
            lambda nn, xx, sample=True: predict_mdn_snn(nn, xx), n, x, M))

    # Bayes+MDN-SNN
    bmdn = BayesianMDNSpikingNet(T=8, K=3)
    load_bayes_mdn_weights(bmdn, os.path.join(HERE, 'bayes_mdn_snn_weights.npz'))
    out['Bayes+MDN-SNN'] = dict(
        net=bmdn,
        predict_mean=lambda x, n=bmdn: predict_bayes_mdn_snn(n, x, sample=False),
        predict_mc=lambda x, M=10, n=bmdn: mc_average(predict_bayes_mdn_snn, n, x, M))

    return out
