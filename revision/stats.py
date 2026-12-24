"""Metrics, resampling intervals and paired tests used in the tables."""
import numpy as np
from scipy import stats as st
from scipy.stats import rankdata


def auc(y, p):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def binary(y, p, th):
    from sklearn.metrics import average_precision_score
    q = (p >= th).astype(int)
    tp, fp, fn, tn = [int(((q == a) & (y == b)).sum()) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))]
    d = lambda a, b: a / b if b else 0.0
    P1, R1, P0, R0 = d(tp, tp + fp), d(tp, tp + fn), d(tn, tn + fn), d(tn, tn + fp)
    return dict(acc=(tp + tn) / len(y), prec1=P1, rec1=R1, f1=d(2 * P1 * R1, P1 + R1), prec0=P0, rec0=R0, f0=d(2 * P0 * R0, P0 + R0),
                bacc=(R1 + R0) / 2, macro_f1=(d(2 * P1 * R1, P1 + R1) + d(2 * P0 * R0, P0 + R0)) / 2,
                auc=auc(y, p), ap=average_precision_score(y, p), brier=float(np.mean((p - y) ** 2)), tp=tp, fp=fp, fn=fn, tn=tn)


def multi_cm(y, q, C=5):
    return np.bincount(y * C + q, minlength=C * C).reshape(C, C)


def from_cm(M):
    tp = np.diag(M); P = tp / np.maximum(M.sum(0), 1); R = tp / np.maximum(M.sum(1), 1)
    F = 2 * tp / np.maximum(M.sum(0) + M.sum(1), 1); s = M.sum(1)
    return dict(acc=tp.sum() / M.sum(), macro_f1=F.mean(), weighted_f1=(F * s).sum() / s.sum(), bacc=R.mean(), prec=P, rec=R, f1=F, support=s)


def corrected_t(diff, ratio=0.25):
    """Nadeau-Bengio corrected paired t-test over CV folds; ratio = n_test / n_train."""
    k = len(diff); v = diff.var(ddof=1)
    if v == 0:
        return 0.0, 1.0
    t = diff.mean() / np.sqrt((1 / k + ratio) * v)
    return float(t), float(2 * st.t.sf(abs(t), k - 1))


def t_ci(x):
    x = np.asarray(x); h = st.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]); r = np.empty(m); r[o] = np.minimum(adj, 1)
    return r


def cluster_boot(groups, fn, B=2000, seed=0):
    """Resample patients (all their recordings together). fn(weights) -> array of statistics."""
    u, g = np.unique(groups, return_inverse=True); rng = np.random.default_rng(seed)
    return np.array([fn(np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[g]) for _ in range(B)])


def boot_p(d):
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / len(d)))
