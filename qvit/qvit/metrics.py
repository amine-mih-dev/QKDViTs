"""Metrics (NumPy only -- see npml.py, value-identical to scikit-learn -- so analysis runs without PyTorch).

Accuracy is reported together with the number of correct predictions and the number of test samples.
  Multiclass AUC = one-vs-rest, macro-averaged (unweighted) over classes.
Calibration: 15-bin ECE, NLL, multiclass Brier score.
"""
import numpy as np
from .npml import prf, f1_macro, f1_weighted, confusion, roc_auc_binary, roc_auc_ovr_macro


def softmax(z, T=1.0):
    z = np.asarray(z, dtype=np.float64) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece_score(p, y, bins=15):
    conf = p.max(1); pred = p.argmax(1); acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def classification_metrics(logits, y, num_classes, with_auc=True):
    y = np.asarray(y); logits = np.asarray(logits)
    p = softmax(logits); pred = p.argmax(1)
    K = num_classes
    out = dict(n=int(len(y)), n_correct=int((pred == y).sum()))
    out["acc"] = out["n_correct"] / max(1, out["n"])
    out["macro_f1"] = f1_macro(y, pred, K, present_only=True)
    out["weighted_f1"] = f1_weighted(y, pred, K)
    P, R, F, S = prf(y, pred, K)
    out["per_class"] = dict(precision=P.tolist(), recall=R.tolist(), f1=F.tolist(), support=S.tolist())
    pres = S > 0
    out["macro_recall"] = float(np.mean(R[pres])) if pres.any() else 0.0
    out["macro_precision"] = float(np.mean(P[pres])) if pres.any() else 0.0
    out["n_classes_present"] = int(pres.sum())
    out["confusion"] = confusion(y, pred, K).tolist()
    if with_auc:
        try:
            present = np.unique(y)
            if len(present) == K:
                out["auc_ovr_macro"] = roc_auc_ovr_macro(y, p)
            else:  # some class absent in this split: macro over present classes
                out["auc_ovr_macro"] = float(np.mean([roc_auc_binary(y == k, p[:, k]) for k in present]))
        except Exception:
            out["auc_ovr_macro"] = float("nan")
        try:  # micro-average AUC (the metric used in the original manuscript)
            out["auc_micro"] = roc_auc_binary(np.eye(K)[y].ravel(), p.ravel())
        except Exception:
            out["auc_micro"] = float("nan")
    eps = 1e-12
    out["nll"] = float(-np.mean(np.log(p[np.arange(len(y)), y] + eps)))
    onehot = np.eye(num_classes)[y]
    out["brier"] = float(np.mean(np.sum((p - onehot) ** 2, 1)))
    out["ece"] = ece_score(p, y)
    out["mean_conf"] = float(p.max(1).mean())
    out["mean_entropy"] = float(np.mean(-np.sum(p * np.log(p + eps), 1)))
    return out


def bootstrap_ci(y, pred, num_classes, B=2000, seed=0, metric="acc"):
    rng = np.random.default_rng(seed); n = len(y); vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if metric == "acc":
            vals.append((pred[i] == y[i]).mean())
        else:
            vals.append(f1_macro(y[i], pred[i], num_classes, present_only=True))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_delta(y, pred_a, pred_b, num_classes, B=2000, seed=0, metric="macro_f1"):
    """CI of metric(b) - metric(a) on the same test images."""
    rng = np.random.default_rng(seed); n = len(y); d = []
    f = (lambda yy, pp: (pp == yy).mean()) if metric == "acc" else \
        (lambda yy, pp: f1_macro(yy, pp, num_classes, present_only=True))
    for _ in range(B):
        i = rng.integers(0, n, n)
        d.append(f(y[i], pred_b[i]) - f(y[i], pred_a[i]))
    d = np.array(d)
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.mean(d <= 0))


def mcnemar_exact(y, pred_a, pred_b):
    """Exact (binomial) McNemar test on paired errors."""
    a_ok = pred_a == y; b_ok = pred_b == y
    n01 = int(np.sum(a_ok & ~b_ok)); n10 = int(np.sum(~a_ok & b_ok))
    if n01 + n10 == 0:
        return dict(n01=n01, n10=n10, p=1.0)
    return dict(n01=n01, n10=n10, p=_binom_two_sided_half(n10, n01 + n10))


def _binom_two_sided_half(k, n):
    """Exact two-sided binomial p-value for H0: p = 0.5 (equals scipy.stats.binomtest(k, n, 0.5).pvalue)."""
    from math import comb
    m = min(k, n - k)
    tail = sum(comb(n, i) for i in range(m + 1)) / 2.0 ** n
    return float(min(1.0, 2.0 * tail))


def risk_coverage(logits, y, coverages=(1.0, 0.95, 0.9, 0.8)):
    p = softmax(logits); conf = p.max(1); pred = p.argmax(1)
    order = np.argsort(-conf); out = {}
    for c in coverages:
        k = max(1, int(round(c * len(y))))
        sel = order[:k]
        out[f"acc@{int(c*100)}"] = float((pred[sel] == y[sel]).mean())
    return out


def ood_scores(logits_in, logits_out):
    """Max-softmax-probability OOD detection: AUROC (in = positive) and FPR at 95% TPR."""
    s_in = softmax(logits_in).max(1); s_out = softmax(logits_out).max(1)
    y = np.r_[np.ones(len(s_in)), np.zeros(len(s_out))]; s = np.r_[s_in, s_out]
    auroc = roc_auc_binary(y, s)
    thr = np.percentile(s_in, 5)
    fpr95 = float(np.mean(s_out >= thr))
    return dict(auroc=auroc, fpr_at_95tpr=fpr95, mean_msp_in=float(s_in.mean()), mean_msp_out=float(s_out.mean()))


def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    return float(hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro") + 1e-12))
