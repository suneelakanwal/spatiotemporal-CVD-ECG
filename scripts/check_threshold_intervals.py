"""Coverage of single-model intervals when calibration and thresholds come from inner folds, as in production.

    python -W ignore scripts/check_threshold_intervals.py --cohorts 200 --out docs/threshold_interval_coverage.csv

Artificial cohorts only. In each outer fold the production functions fit the calibration and choose the three
thresholds from inner out-of-fold predictions. Two targets are checked:
  procedure  average value for models produced by this procedure on new cohorts of the same size
  fitted     average true value of the 25 models and thresholds actually produced for that cohort
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from check_interval_coverage import BETA, K, N, R, pair, population_auc, risk  # noqa: E402
from cvd.evaluation import framingham as ev  # noqa: E402
from cvd.training.framingham import choose_thresholds, fit_calibration  # noqa: E402

DRAWS, RULES = 400, {"target_specificity": 0.8, "target_sensitivity": 0.8}
PARTS = ["sensitivity", "specificity", "ppv", "npv", "f1"]
SHOWN = ["auroc", "auprc", "brier", "calibration_intercept", "calibration_slope"] + [f"{t}.{k}" for t in ev.POINTS for k in PARTS]
logit = lambda p: np.log(p / (1 - p))


def population(p, t, thresholds):
    """True metric values in a population whose members have risks t."""
    o = np.argsort(-p, kind="stable")
    tp, flagged = np.cumsum(t[o]), np.arange(1, len(t) + 1)
    a, b = ev.w_calibration(t, p, np.ones((1, len(t))))
    v = [population_auc(p, t), (t[o] * tp / flagged).sum() / t.sum(), (t * (1 - p)**2 + (1 - t) * p**2).mean(), a[0], b[0]]
    for k in ev.POINTS:
        f = p >= thresholds[k]
        sens, spec, ppv, npv = t[f].sum() / t.sum(), (1 - t)[~f].sum() / (1 - t).sum(), t[f].mean(), (1 - t)[~f].mean()
        v += [sens, spec, ppv, npv, 2 * ppv * sens / (ppv + sens)]
    return v


def cohort(i):
    with threadpool_limits(1):
        rng = np.random.default_rng([11, i])
        X = rng.normal(size=(N, len(BETA)))
        y = (rng.random(N) < risk(X, "different")).astype(int)
        XT = np.random.default_rng(12345).normal(size=(30000, len(BETA)))
        t = risk(XT, "different")
        preds, true = {"logistic": {}, "boosting": {}}, {"logistic": [], "boosting": []}
        for r in range(R):
            for f, (tr, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=r).split(X, y)):
                for m, (make, _) in zip(preds, pair("different")):
                    inner = logit(cross_val_predict(make(), X[tr], y[tr], cv=StratifiedKFold(5, shuffle=True, random_state=r), method="predict_proba")[:, 1])
                    a, b = fit_calibration(y[tr], inner)
                    cal = lambda s: 1 / (1 + np.exp(-(a * s + b)))
                    thr = choose_thresholds(y[tr], cal(inner), RULES)
                    model = make().fit(X[tr], y[tr])
                    s = logit(model.predict_proba(X[te])[:, 1])
                    d = pd.DataFrame({"row_id": te, "y_true": y[te], "score": s, "prob": cal(s)})
                    for k in ev.POINTS:
                        d[f"flag_{k}"] = (d.prob >= thr[k]).astype(int)
                    preds[m][r, f] = d
                    true[m].append(population(cal(logit(model.predict_proba(XT)[:, 1])), t, thr))
        boot, one, rows = ev.bootstrap(preds, N, DRAWS, seed=i), np.ones((1, N)), []
        for m in preds:
            est, reps, tv = ev.estimates(preds[m], one), ev.by_repeat(preds[m], N), np.mean(true[m], 0)
            folds = [ev.estimates({k: d}, one) for k, d in preds[m].items()]
            for j, k in enumerate(SHOWN):
                e = float(est[k][0])
                rows.append((m, k, "adjusted bootstrap", e, *ev.adjusted_interval(e, boot[m][k], reps[k]), tv[j]))
                rows.append((m, k, "Nadeau-Bengio on folds", *ev.corrected_interval(np.array([float(v[k][0]) for v in folds]), K, .95)[:3], tv[j]))
        return pd.DataFrame(rows, columns=["model", "metric", "interval", "estimate", "low", "high", "fitted"]).assign(cohort=i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--out")
    a = ap.parse_args()
    t0 = time.time()
    d = pd.concat(Parallel(a.jobs, verbose=5)(delayed(cohort)(i) for i in range(a.cohorts)))
    keys = ["model", "metric", "interval"]
    d["target"] = d.groupby(keys).fitted.transform("mean")
    d["procedure_ok"] = (d.low <= d.target) & (d.target <= d.high)
    d["fitted_ok"] = (d.low <= d.fitted) & (d.fitted <= d.high)
    d["half"] = (d.high - d.low) / 2
    t = d.groupby(keys, sort=False).agg(true_value=("target", "first"), mean_estimate=("estimate", "mean"), sd_of_estimate=("estimate", "std"),
                                        mean_half_width=("half", "mean"), covers_procedure=("procedure_ok", "mean"), covers_fitted=("fitted_ok", "mean")).reset_index()
    print(t.round(3).to_string(index=False), f"\n{a.cohorts} cohorts, {time.time() - t0:.0f}s")
    if a.out:
        t.assign(cohorts=a.cohorts).to_csv(a.out, index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
