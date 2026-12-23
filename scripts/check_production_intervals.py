"""Coverage of the intervals computed by the PRODUCTION functions in cvd/evaluation/framingham.py.

    python -W ignore scripts/check_production_intervals.py --cohorts 400 --out docs/production_interval_coverage.csv

Sensitivity, specificity, PPV, NPV and F1 use one fixed cut-off here, which the pipeline never does; for those
metrics see check_threshold_intervals.py. Artificial cohorts only, independent of those in check_interval_coverage.py (which compares candidate
methods and also defines the cohorts, models and scenarios used here). "True" is the average value, in a
large population, of the metric for models produced by this training procedure.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from check_interval_coverage import BETA, K, N, R, pair, population_auc, risk  # noqa: E402
from cvd.evaluation import framingham as ev  # noqa: E402

DRAWS, THRESHOLD, LEVELS = 400, 0.15, (0.95, 1 - 0.05 / 3)
SHOWN = ["auroc", "auprc", "brier", "calibration_intercept", "calibration_slope",
         "youden.sensitivity", "youden.specificity", "youden.ppv", "youden.npv", "youden.f1"]


def population(p, t):
    """Metric values in a population whose members have true risks t."""
    o = np.argsort(-p, kind="stable")
    tp, flagged = np.cumsum(t[o]), np.arange(1, len(t) + 1)
    a, b = ev.w_calibration(t, p, np.ones((1, len(t))))
    f = p > THRESHOLD
    sens, spec, ppv, npv = t[f].sum() / t.sum(), (1 - t)[~f].sum() / (1 - t).sum(), t[f].mean(), (1 - t)[~f].mean()
    return [population_auc(p, t), (t[o] * tp / flagged).sum() / t.sum(), (t * (1 - p)**2 + (1 - t) * p**2).mean(),
            a[0], b[0], sens, spec, ppv, npv, 2 * ppv * sens / (ppv + sens)]


def cohort(i, scenario):
    with threadpool_limits(1):
        rng = np.random.default_rng([7, i, scenario == "equal"])
        X = rng.normal(size=(N, len(BETA)))
        y = (rng.random(N) < risk(X, scenario)).astype(int)
        XT = np.random.default_rng(12345).normal(size=(30000, len(BETA)))
        t = risk(XT, scenario)
        preds, true = {"A": {}, "B": {}}, {"A": [], "B": []}
        for r in range(R):
            for f, (tr, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=r).split(X, y)):
                for m, (make, c) in zip("AB", pair(scenario)):
                    model = make().fit(X[tr][:, c], y[tr])
                    p = model.predict_proba(X[te][:, c])[:, 1]
                    d = pd.DataFrame({"row_id": te, "y_true": y[te], "score": p, "prob": p})
                    for k in ev.POINTS:
                        d[f"flag_{k}"] = (p > THRESHOLD).astype(int)
                    preds[m][r, f] = d
                    true[m].append(population(model.predict_proba(XT[:, c])[:, 1], t))
        boot = ev.bootstrap(preds, N, DRAWS, seed=i)
        reps = {m: ev.by_repeat(preds[m], N) for m in "AB"}
        one, rows = np.ones((1, N)), []
        for m in "AB":
            est = ev.estimates(preds[m], one)
            for j, k in enumerate(SHOWN):
                e = float(est[k][0])
                rows.append((m, k, "adjusted bootstrap", .95, e, *ev.adjusted_interval(e, boot[m][k], reps[m][k]), np.mean(true[m], 0)[j], np.nan))
        auc = {m: np.array([ev.w_auroc(d.y_true.to_numpy(), d.score.to_numpy(), np.ones((1, len(d))))[0] for d in preds[m].values()]) for m in "AB"}
        diff, td = auc["A"] - auc["B"], np.mean(true["A"], 0)[0] - np.mean(true["B"], 0)[0]
        for level in LEVELS:
            e, lo, hi, p = ev.corrected_interval(diff, K, level)
            rows.append(("A - B", "auroc", "Nadeau-Bengio", level, e, lo, hi, td, p))
            rows.append(("A - B", "auroc", "adjusted bootstrap", level, e, *ev.adjusted_interval(
                e, boot["A"]["auroc"] - boot["B"]["auroc"], reps["A"]["auroc"] - reps["B"]["auroc"], level), td, np.nan))
        return pd.DataFrame(rows, columns=["model", "metric", "interval", "level", "estimate", "low", "high", "true", "p"]).assign(cohort=i, scenario=scenario)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", type=int, default=400)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--out")
    ap.add_argument("--raw", help="also save one row per artificial cohort")
    a = ap.parse_args()
    t0 = time.time()
    d = pd.concat(Parallel(a.jobs)(delayed(cohort)(i, s) for s in ("different", "equal") for i in range(a.cohorts)))
    if a.raw:
        d.to_csv(a.raw, index=False)
    keys = ["scenario", "model", "metric", "interval", "level"]
    d["target"] = d.groupby(keys)["true"].transform("mean")
    d.loc[(d.scenario == "equal") & (d.model == "A - B"), "target"] = 0.0
    d["covered"] = (d.low <= d.target) & (d.target <= d.high)
    g = d.groupby(keys, sort=False)
    t = g.agg(true_value=("target", "first"), mean_estimate=("estimate", "mean"), sd_of_estimate=("estimate", "std"),
              coverage=("covered", "mean")).reset_index()
    t["simulation_error"] = np.sqrt(t.coverage * (1 - t.coverage) / a.cohorts)
    print(t.round(4).to_string(index=False))
    e = d[(d.model == "A - B") & (d.level == 0.95)].set_index(["scenario", "cohort", "interval"])
    for s in ("different", "equal"):
        nb, bt = e.loc[s].xs("Nadeau-Bengio", level=1), e.loc[s].xs("adjusted bootstrap", level=1)
        side = np.where(nb.estimate > 0, bt.low > 0, bt.high < 0)
        print(f"{s}: Nadeau-Bengio p < 0.05 in {np.mean(nb.p < .05):.3f}; full decision rule met in {np.mean((nb.p < .05) & side):.3f}")
    print(f"{a.cohorts} cohorts per scenario, {time.time() - t0:.0f}s")
    if a.out:
        t.assign(cohorts=a.cohorts).to_csv(a.out, index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
