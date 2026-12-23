"""How often does each "95%" interval contain the true value? Artificial cohorts only.

    python -W ignore scripts/check_interval_coverage.py --sims 600 --out docs/interval_coverage.csv

Cohorts have 4,240 patients and about 14% events; evaluation is 5-fold CV repeated 5 times.
Two scenarios: models that truly differ, and models whose true AUROCs are equal by symmetry.
Two targets: "procedure" is the expected AUROC of models trained on new cohorts of this size;
"fitted" is the true AUROC of the 25 models that were actually trained.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

INTERCEPT = float(os.environ.get("SIM_INTERCEPT", -2.05))  # -2.05 gives about 14% events
N, B, R, K = 4240, 400, 5, 5
BETA = np.array([.6, .3, .3, .2, .2, .15, .1, .1] + [0] * 7)


def risk(X, scenario):
    eta = X @ BETA + INTERCEPT + (.15 * X[:, 0] * X[:, 1] if scenario == "different" else 0)
    return 1 / (1 + np.exp(-eta))


def population_auc(score, prob):
    """AUROC in a large population, using each member's true risk instead of a random label."""
    o = np.argsort(score, kind="stable")
    pos, neg = prob[o], 1 - prob[o]
    return float((pos * (np.cumsum(neg) - neg / 2)).sum() / (pos.sum() * neg.sum()))


def boosting():
    return HistGradientBoostingClassifier(max_iter=40, learning_rate=.08, max_leaf_nodes=6, early_stopping=False)


def pair(scenario):
    """(model, columns) for A and B. Predictors 1 and 2 have equal effects, so dropping either is equivalent."""
    every = np.arange(len(BETA))
    if scenario == "different":
        return [(LogisticRegression, every), (boosting, every)]
    return [(boosting, np.delete(every, 1)), (boosting, np.delete(every, 2))]


def boot_auc(y, p, w):
    a, b = p[y == 1][:, None], p[y == 0][None]
    win = ((a > b) + .5 * (a == b)).astype(np.float32)
    wp, wn = w[:, y == 1], w[:, y == 0]
    return ((wp @ win) * wn).sum(1) / (wp.sum(1) * wn.sum(1))


def simulate(i, scenario):
    with threadpool_limits(1):
        rng = np.random.default_rng([i, scenario == "equal"])
        X = rng.normal(size=(N, len(BETA)))
        y = (rng.random(N) < risk(X, scenario)).astype(int)
        XT = np.random.default_rng(12345).normal(size=(60000, len(BETA)))  # the same population for every cohort
        prob = risk(XT, scenario)
        w = rng.multinomial(N, np.full(N, 1 / N), size=B).astype(np.float32)
        auc, true, boot, mean_p = np.zeros((R, K, 2)), np.zeros((R, K, 2)), np.zeros((B, 2)), np.zeros((N, 2))
        for r in range(R):
            for f, (tr, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=r).split(X, y)):
                for m, (make, c) in enumerate(pair(scenario)):
                    model = make().fit(X[tr][:, c], y[tr])
                    p = model.predict_proba(X[te][:, c])[:, 1]
                    mean_p[te, m] += p / R
                    auc[r, f, m] = roc_auc_score(y[te], p)
                    true[r, f, m] = population_auc(model.predict_proba(XT[:, c])[:, 1], prob)
                    boot[:, m] += boot_auc(y[te], p, w[:, te]) / (R * K)
        averaged = np.column_stack([boot_auc(y, mean_p[:, m], w) for m in (0, 1)])
        averaged_est = np.array([roc_auc_score(y, mean_p[:, m]) for m in (0, 1)])
        return auc, true, boot, averaged, averaged_est


def intervals(folds, boot, averaged, averaged_est):
    d = folds.ravel()
    m, sd, t = d.mean(), d.std(ddof=1), stats.t.ppf(.975, R * K - 1)
    sym = lambda c, se, q=1.959964: (c - q * se, c + q * se)
    se = boot.std(ddof=1)
    return {"25 folds as independent": sym(m, sd / np.sqrt(R * K), t),
            "Nadeau-Bengio": sym(m, sd * np.sqrt(1 / (R * K) + 1 / (K - 1)), t),
            "patient bootstrap, percentile": tuple(np.percentile(boot, [2.5, 97.5])),
            "patient bootstrap, normal": sym(m, se),
            "patient bootstrap + repeat variance": sym(m, np.sqrt(se**2 + folds.mean(1).var(ddof=1))),
            "bootstrap of patient-averaged predictions": tuple(np.percentile(averaged, [2.5, 97.5]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=600)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--out")
    a = ap.parse_args()
    rows, t0 = [], time.time()
    for scenario in ("different", "equal"):
        res = Parallel(a.jobs)(delayed(simulate)(i, scenario) for i in range(a.sims))
        for what, g in (("A", lambda v: v[..., 0]), ("B", lambda v: v[..., 1]), ("A - B", lambda v: v[..., 0] - v[..., 1])):
            target = 0.0 if (scenario, what) == ("equal", "A - B") else np.mean([g(r[1]).mean() for r in res])
            est = np.array([g(r[0]).mean() for r in res])
            fitted = np.array([g(r[1]).mean() for r in res])
            ci = [intervals(*(g(r[j]) for j in (0, 2, 3, 4))) for r in res]
            for k in ci[0]:
                lo, hi = np.array([c[k] for c in ci]).T
                rows.append({"scenario": scenario, "quantity": what, "interval": k, "true_value": target,
                             "covers_procedure": np.mean((lo <= target) & (target <= hi)),
                             "covers_fitted": np.mean((lo <= fitted) & (fitted <= hi)),
                             "mean_half_width": np.mean(hi - lo) / 2, "sd_of_estimate": est.std(ddof=1),
                             "sd_from_training": fitted.std(ddof=1)})
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False), f"\n{a.sims} cohorts per scenario, {time.time() - t0:.0f}s")
    if a.out:
        t.assign(cohorts=a.sims).to_csv(a.out, index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
