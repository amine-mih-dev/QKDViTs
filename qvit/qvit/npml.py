"""NumPy re-implementations of the few scikit-learn routines used by the pipeline.

They return exactly the same values as scikit-learn 1.x (verified against sklearn 1.9 on random inputs and on
the actual ZPDD group structure), so the experiment suite runs on machines where scikit-learn / SciPy cannot
be installed (e.g. slow or filtered networks).  The paper cites scikit-learn for the definitions.
"""
from collections import defaultdict
import numpy as np


# ----------------------------------------------------------------------------- StratifiedGroupKFold
def stratified_group_kfold(y, groups, n_splits, seed):
    """Identical to sklearn.model_selection.StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split."""
    rng = np.random.RandomState(seed)
    y = np.asarray(y)
    _, y_inv, y_cnt = np.unique(y, return_inverse=True, return_counts=True)
    n_classes = len(y_cnt)
    _, groups_inv, groups_cnt = np.unique(groups, return_inverse=True, return_counts=True)
    if n_splits > len(groups_cnt):
        raise ValueError(f"Cannot have n_splits={n_splits} greater than the number of groups {len(groups_cnt)}")
    ypg = np.zeros((len(groups_cnt), n_classes))
    for c, g in zip(y_inv, groups_inv):
        ypg[g, c] += 1
    ypf = np.zeros((n_splits, n_classes))
    gpf = defaultdict(set)
    perm = np.arange(len(groups_cnt))
    rng.shuffle(perm)
    ypg = ypg[perm]
    inv = np.empty_like(perm); inv[perm] = np.arange(perm.size)
    groups_inv = inv[groups_inv]
    order = np.argsort(-np.std(ypg, axis=1), kind="stable")
    ycnt = y_cnt.reshape(1, -1)
    for gi in order:
        gy = ypg[gi]
        best, min_eval, min_n = None, np.inf, np.inf
        for i in range(n_splits):
            ypf[i] += gy
            ev = np.mean(np.std(ypf / ycnt, axis=0))
            ypf[i] -= gy
            ns = np.sum(ypf[i])
            if ev < min_eval or (np.isclose(ev, min_eval) and ns < min_n):
                min_eval, min_n, best = ev, ns, i
        ypf[best] += gy
        gpf[best].add(gi)
    n = len(y)
    out = []
    for i in range(n_splits):
        te = np.array([idx for idx, g in enumerate(groups_inv) if g in gpf[i]], dtype=int)
        mask = np.ones(n, bool); mask[te] = False
        out.append((np.arange(n)[mask], te))
    return out


# ----------------------------------------------------------------------------- classification metrics
def confusion(y, pred, K):
    cm = np.zeros((K, K), dtype=np.int64)
    np.add.at(cm, (np.asarray(y, int), np.asarray(pred, int)), 1)
    return cm


def prf(y, pred, K):
    """Per-class precision, recall, F1, support (zero_division=0), as sklearn precision_recall_fscore_support."""
    cm = confusion(y, pred, K).astype(float)
    tp = np.diag(cm); pp = cm.sum(0); sup = cm.sum(1)
    P = np.divide(tp, pp, out=np.zeros(K), where=pp > 0)
    R = np.divide(tp, sup, out=np.zeros(K), where=sup > 0)
    den = P + R
    F = np.divide(2 * P * R, den, out=np.zeros(K), where=den > 0)
    return P, R, F, sup.astype(np.int64)


def f1_macro(y, pred, K, present_only=False):
    """Macro-F1.  present_only=True averages over the classes that occur in y (test folds of a small
    grouped cross-validation may miss a class; counting it as F1 = 0 would penalise the model for the split)."""
    _, _, F, S = prf(y, pred, K)
    return float(np.mean(F[S > 0])) if present_only and (S > 0).any() else float(np.mean(F))


def f1_weighted(y, pred, K):
    _, _, F, S = prf(y, pred, K)
    return float(np.sum(F * S) / max(1, S.sum()))


def _rankdata_avg(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    s = a[order]
    ranks = np.empty(len(a), dtype=np.float64)
    i = 0
    n = len(a)
    # vectorised tie handling
    diff = np.r_[True, s[1:] != s[:-1], True]
    idx = np.flatnonzero(diff)
    for k in range(len(idx) - 1):
        lo, hi = idx[k], idx[k + 1]
        ranks[order[lo:hi]] = 0.5 * (lo + hi - 1) + 1
    return ranks


def roc_auc_binary(y01, score):
    """Area under the ROC curve (Mann-Whitney U with average ranks for ties) = sklearn roc_auc_score."""
    y01 = np.asarray(y01).astype(bool)
    n1 = y01.sum(); n0 = len(y01) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("only one class present")
    r = _rankdata_avg(score)
    return float((r[y01].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def roc_auc_ovr_macro(y, P):
    return float(np.mean([roc_auc_binary(np.asarray(y) == k, P[:, k]) for k in range(P.shape[1])]))


def roc_curve(y01, score):
    """FPR, TPR, thresholds with all distinct thresholds (drop_intermediate=False)."""
    y01 = np.asarray(y01).astype(float); score = np.asarray(score, dtype=np.float64)
    o = np.argsort(-score, kind="mergesort"); s = score[o]; yy = y01[o]
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(yy)[distinct]; fps = (1 + distinct) - tps
    tps = np.r_[0, tps]; fps = np.r_[0, fps]; thr = np.r_[np.inf, s[distinct]]
    return fps / max(fps[-1], 1), tps / max(tps[-1], 1), thr
