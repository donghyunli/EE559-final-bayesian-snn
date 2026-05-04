"""
Per-class precision / recall / F1 / accuracy for all 6 trained models on
the MNIST test set.

For Bayesian models we report two prediction modes side by side:
  - mean: posterior-mean weights (single deterministic forward)
  - MC:   M-sample averaged predictive distribution
"""
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from train import load_mnist
from metrics import confusion_matrix, per_class_metrics, macro_avg, weighted_avg, print_per_class_table
from models_registry import load_all


def predict_all(predict_fn, X, batch_size=256, **kwargs):
    n = X.shape[0]
    out = np.empty(n, dtype=np.int64)
    for s in range(0, n, batch_size):
        xb = X[s:s + batch_size]
        if kwargs:
            p = predict_fn(xb, **kwargs)
        else:
            p = predict_fn(xb)
        out[s:s + batch_size] = p.argmax(1)
    return out


def main(M=10):
    _, _, X_test, y_test = load_mnist()
    models = load_all()

    summary = {}
    print(f"MC samples for Bayesian: M={M}")
    print(f"Test set size: {X_test.shape[0]}\n")

    print("=" * 72)
    print("Per-class metrics (mean prediction)")
    print("=" * 72)
    full = {}
    for name, M_ in models.items():
        y_pred = predict_all(M_['predict_mean'], X_test)
        cm = confusion_matrix(y_test, y_pred)
        m = per_class_metrics(cm)
        ma = macro_avg(m); wa = weighted_avg(m)
        acc = float(np.diag(cm).sum() / cm.sum())
        full[name] = dict(per_class=m, macro=ma, weighted=wa, acc=acc, mode='mean')
        print(f"{name:<18} acc={acc:.4f}   macro-F1={ma['f1']:.4f}   weighted-F1={wa['f1']:.4f}")

    print()
    print("=" * 72)
    print("Per-class metrics (MC-averaged prediction, Bayesian only)")
    print("=" * 72)
    for name, M_ in models.items():
        if 'Bayes' not in name:
            continue
        y_pred = predict_all(lambda x, M=M, fn=M_['predict_mc']: fn(x, M), X_test)
        cm = confusion_matrix(y_test, y_pred)
        m = per_class_metrics(cm)
        ma = macro_avg(m); wa = weighted_avg(m)
        acc = float(np.diag(cm).sum() / cm.sum())
        full[name + ' (MC)'] = dict(per_class=m, macro=ma, weighted=wa, acc=acc, mode='mc')
        print(f"{name+' (MC)':<22} acc={acc:.4f}   macro-F1={ma['f1']:.4f}   weighted-F1={wa['f1']:.4f}")

    # Detailed per-class table for the headline model
    print()
    print("=" * 72)
    print("Detailed per-class table -- Bayes+MDN-SNN (MC)")
    print("=" * 72)
    name = 'Bayes+MDN-SNN'
    y_pred = predict_all(lambda x, fn=models[name]['predict_mc']: fn(x, M), X_test)
    cm = confusion_matrix(y_test, y_pred)
    print_per_class_table(name + ' (MC)', cm)

    print()
    print("=" * 72)
    print("Cross-model summary: macro-F1 (mean | MC)")
    print("=" * 72)
    for name in models:
        mean_f1 = full[name]['macro']['f1']
        if name + ' (MC)' in full:
            mc_f1 = full[name + ' (MC)']['macro']['f1']
            print(f"  {name:<20} macro-F1: mean={mean_f1:.4f}   MC={mc_f1:.4f}")
        else:
            print(f"  {name:<20} macro-F1: mean={mean_f1:.4f}   MC=    -")

    np.save(os.path.join(os.path.dirname(__file__), "metrics_summary.npy"), full)
    print("\nSaved metrics_summary.npy")


if __name__ == "__main__":
    main()
