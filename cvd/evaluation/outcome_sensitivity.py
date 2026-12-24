"""How much do the results depend on the patients whose ten-year outcome is unknown, and on early deaths?

Nothing is retrained. The patients with unknown outcome were scored by every outer-fold model; none of these models was
trained on them. In each fold they count with weight 1 / folds, so each of them counts once per repeat.
"""
import numpy as np
import pandas as pd

from cvd.data import outcome
from cvd.training.framingham import run_dir


def wins(a, b):
    a, b = np.asarray(a)[:, None], np.asarray(b)[None]
    return (a > b) + 0.5 * (a == b)


def auroc(y, s, w=None):
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    p, n = w * (y == 1), w * (y == 0)
    use, non = p > 0, n > 0
    return float(p[use] @ wins(s[use], s[non]) @ n[non] / (p.sum() * n.sum()))


def every_assignment(y, s, unknown, u):
    """AUROC for all 2^n ways to give the n unknown patients an outcome. u: weight of each unknown patient."""
    n = len(unknown)
    if n > 20:
        raise ValueError(f"{n} unknown outcomes are too many to try every assignment")
    Z = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(float)          # 1 = event
    pos, neg = s[y == 1], s[y == 0]
    beats_known, beaten_by_known, among = wins(unknown, neg).sum(1), wins(pos, unknown).sum(0), wins(unknown, unknown)
    won = wins(pos, neg).sum() + u * Z @ beats_known + u * (1 - Z) @ beaten_by_known + u**2 * ((Z @ among) * (1 - Z)).sum(1)
    m = Z.sum(1)
    return won / ((len(pos) + u * m) * (len(neg) + u * (n - m)))


def analyses(d, unknown, folds, weight=None):
    """One outer fold: {analysis: AUROC}, and the AUROC of every assignment."""
    y, s, st = d.y_true.to_numpy(), d.score.to_numpy(), d.status.to_numpy()
    alive = np.isin(st, (outcome.NONE, outcome.LATER))
    out = {"main analysis": auroc(y, s), "S4 without early deaths": auroc(y[st != outcome.DIED], s[st != outcome.DIED]),
           "S5 CHD or death": auroc(((y == 1) | (st == outcome.DIED)).astype(int), s),
           "S7 CHD versus alive without CHD": auroc(y[(y == 1) | alive], s[(y == 1) | alive])}
    if (st == outcome.DIED).any():
        k = (y == 1) | (st == outcome.DIED)
        out["S7 CHD versus early death"] = auroc(y[k], s[k])
    if weight is not None:
        out["S3 censoring weights"] = auroc(y, s, weight[d.row_id.to_numpy()])
    every = every_assignment(y, s, unknown, 1 / folds)
    out["S1 all unknown without CHD"], out["S2 all unknown with CHD"] = every[0], every[-1]
    return out, every


def table(out, preds, pairs, folds, weight=None):
    """Mean over folds and repeats, for each model and for each planned difference. S6 gives exact limits."""
    result, every = {}, {}
    for m, runs in preds.items():
        parts = [analyses(d, pd.read_csv(run_dir(out, m, *k) / "unknown_outcome.csv").score.to_numpy(), folds, weight) for k, d in runs.items()]
        result[m] = pd.DataFrame([p[0] for p in parts]).mean().to_dict()
        every[m] = np.mean([p[1] for p in parts], 0)
        result[m] |= {"S6 lowest possible": every[m].min(), "S6 highest possible": every[m].max()}
    rows = [{"model": m, "analysis": k, "auroc": v} for m, r in result.items() for k, v in r.items()]
    for a, b in pairs:
        gap = {k: result[a][k] - result[b][k] for k in result[a] if not k.startswith("S6")}
        gap |= {"S6 lowest possible": (every[a] - every[b]).min(), "S6 highest possible": (every[a] - every[b]).max()}
        rows += [{"model": f"{a} - {b}", "analysis": k, "auroc": v} for k, v in gap.items()]
    return pd.DataFrame(rows)
