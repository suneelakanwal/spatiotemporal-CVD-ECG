"""Power and interval coverage for the planned Framingham comparisons, on ARTIFICIAL cohorts of the analysed size.

    python -W ignore scripts/check_power_revision.py --cohorts 400 --out reports/framingham_revision/power.json

4,224 artificial patients with about 379 events, five repeats of five-fold cross-validation, Nadeau-Bengio interval.
Logistic regression and boosting stand in for the two models being compared; no patient record and no network is used.
  coverage: how often the interval contains the average difference over all cohorts (nominal 95%).
  power:    chance that the interval excludes zero, for a true difference created by shifting the simulated ones.
The stand-ins may vary less than two networks do, so power is also shown for larger standard errors.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from check_interval_coverage import BETA, K, R, pair  # noqa: E402
from cvd.evaluation.framingham import corrected_interval, w_auroc  # noqa: E402

N, INTERCEPT, SECONDARY = 4224, -2.597, 4


def cohort(i, scenario):
    with threadpool_limits(1):
        rng = np.random.default_rng([31, i, scenario == "equal"])
        X = rng.normal(size=(N, len(BETA)))
        extra = .15 * X[:, 0] * X[:, 1] if scenario == "different" else 0
        y = (rng.random(N) < 1 / (1 + np.exp(-(X @ BETA + INTERCEPT + extra)))).astype(int)
        d = []
        for r in range(R):
            for tr, te in StratifiedKFold(K, shuffle=True, random_state=r).split(X, y):
                one = np.ones((1, len(te)))
                d.append(np.subtract(*(w_auroc(y[te], make().fit(X[tr][:, c], y[tr]).predict_proba(X[te][:, c])[:, 1], one)[0] for make, c in pair(scenario))))
        e, lo, hi, _ = corrected_interval(np.array(d), K, .95)
        return y.sum(), e, (hi - lo) / 2 / stats.t.ppf(.975, K * R - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", type=int, default=400)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, crit = {"patients": N, "cohorts": a.cohorts, "secondary_comparisons": SECONDARY}, lambda m: stats.t.ppf(1 - .025 / m, K * R - 1)
    for scenario in ("different", "equal"):
        n, e, se = np.array(Parallel(a.jobs)(delayed(cohort)(i, scenario) for i in range(a.cohorts))).T
        dev, r = e - e.mean(), {"mean_events": round(n.mean(), 1), "mean_difference": round(e.mean(), 5), "sd_of_estimate": round(e.std(ddof=1), 5), "mean_standard_error": round(se.mean(), 5)}
        r["coverage"] = {f"nominal_{lv}": round(float(np.mean(abs(dev) < crit(m) * se)), 4) for lv, m in (("95", 1), ("98.75", SECONDARY))}
        r["coverage_simulation_error_95"] = round(1.96 * np.sqrt(.95 * .05 / a.cohorts), 4)
        grid = np.arange(0, .0801, .0005)
        r["power"] = {}
        for factor in (1, 1.5, 2):
            for name, m in (("primary", 1), ("strictest_holm_step", SECONDARY)):
                p = np.array([np.mean((g + factor * dev) / (factor * se) > crit(m)) for g in grid])
                r["power"][f"{name}, standard error x{factor}"] = {"at_0.02": round(float(p[40]), 3), "at_0.03": round(float(p[60]), 3), "difference_with_80_percent_power": round(float(grid[np.argmax(p >= .8)]), 4)}
        # Equivalence: chance that the whole 95% interval lies inside +-0.02 when the true difference is zero.
        r["chance_of_showing_within_0.02_if_no_difference"] = {f"standard error x{f}": round(float(np.mean((abs(f * dev) + crit(1) * f * se) < .02)), 3) for f in (.5, 1, 1.5)}
        out[scenario] = r
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
