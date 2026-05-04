"""
Per-class precision / recall / F1 from a confusion matrix.

Confusion matrix convention: cm[i, j] = number of true-class-i predicted-class-j.
Per class c:
    precision_c = cm[c, c] / cm[:, c].sum()
    recall_c    = cm[c, c] / cm[c, :].sum()
    f1_c        = 2 * P * R / (P + R)
Macro average: unweighted mean over classes.
Weighted average: weighted by support (true class count).
"""
import numpy as np


def confusion_matrix(y_true, y_pred, n_cls=10):
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_metrics(cm):
    n_cls = cm.shape[0]
    support = cm.sum(axis=1).astype(np.float64)
    pred_count = cm.sum(axis=0).astype(np.float64)
    diag = np.diag(cm).astype(np.float64)
    precision = np.where(pred_count > 0, diag / np.maximum(pred_count, 1), 0.0)
    recall    = np.where(support    > 0, diag / np.maximum(support,    1), 0.0)
    denom = precision + recall
    f1 = np.where(denom > 0, 2 * precision * recall / np.maximum(denom, 1e-12), 0.0)
    return dict(precision=precision, recall=recall, f1=f1, support=support.astype(int))


def macro_avg(m):
    return dict(precision=m['precision'].mean(),
                recall=m['recall'].mean(),
                f1=m['f1'].mean())


def weighted_avg(m):
    w = m['support'] / m['support'].sum()
    return dict(precision=(m['precision'] * w).sum(),
                recall=(m['recall'] * w).sum(),
                f1=(m['f1'] * w).sum())


def print_per_class_table(name, cm):
    m = per_class_metrics(cm)
    print(f"\n--- {name} ---")
    print(f"{'class':>5}  {'precision':>10}  {'recall':>10}  {'f1':>10}  {'support':>10}")
    for c in range(cm.shape[0]):
        print(f"{c:>5}  {m['precision'][c]:>10.4f}  {m['recall'][c]:>10.4f}  "
              f"{m['f1'][c]:>10.4f}  {m['support'][c]:>10d}")
    ma = macro_avg(m); wa = weighted_avg(m)
    acc = np.diag(cm).sum() / cm.sum()
    print(f"{'macro':>5}  {ma['precision']:>10.4f}  {ma['recall']:>10.4f}  {ma['f1']:>10.4f}")
    print(f"{'weight':>5}  {wa['precision']:>10.4f}  {wa['recall']:>10.4f}  {wa['f1']:>10.4f}")
    print(f"  accuracy = {acc:.4f}")
    return m, ma, wa, acc
