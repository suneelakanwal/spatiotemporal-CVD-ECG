"""Which AUROC differences can the study detect at the old and the corrected event rate? Artificial cohorts only.

    python -W ignore scripts/check_power.py --cohorts 400 --out reports/corrected_outcome/power.json

Two models (logistic regression and boosting, as in check_interval_coverage.py) are compared with the planned
Nadeau-Bengio test over 5 x 5-fold cross-validation. Power at other true differences comes from shifting the
simulated differences, which assumes that their spread does not depend on their size. The planned decision rule also
needs the bootstrap interval, so these values are slightly optimistic. The two networks of the primary comparison may
vary more or less than these two models.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from check_interval_coverage import BETA, K, N, R, pair  # noqa: E402
from cvd.evaluation.framingham import corrected_interval, w_auroc  # noqa: E402

RATES = {"original label, 15.2% events": -1.945, "corrected outcome, 8.9% events": -2.6}


def cohort(i, intercept):
    with threadpool_limits(1):
        rng = np.random.default_rng([21, i])
        X = rng.normal(size=(N, len(BETA)))
        y = (rng.random(N) < 1 / (1 + np.exp(-(X @ BETA + intercept + .15 * X[:, 0] * X[:, 1])))).astype(int)
        d = []
        for r in range(R):
            for tr, te in StratifiedKFold(K, shuffle=True, random_state=r).split(X, y):
                one = np.ones((1, len(te)))
                d.append(np.subtract(*(w_auroc(y[te], make().fit(X[tr][:, c], y[tr]).predict_proba(X[te][:, c])[:, 1], one)[0] for make, c in pair("different"))))
        e, lo, hi, _ = corrected_interval(np.array(d), K, .95)
        return y.sum(), e, (hi - lo) / 2 / stats.t.ppf(.975, K * R - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", type=int, default=400)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--out")
    a = ap.parse_args()
    t0, out = time.time(), {"cohorts_per_rate": a.cohorts}
    for name, b in RATES.items():
        n, e, se = np.array(Parallel(a.jobs)(delayed(cohort)(i, b) for i in range(a.cohorts))).T
        dev, grid = e - e.mean(), np.arange(0, .0601, .0005)
        r = {"mean_events": round(n.mean(), 1), "mean_difference": round(e.mean(), 4), "sd_of_difference": round(e.std(ddof=1), 5), "mean_standard_error": round(se.mean(), 5)}
        for label, m in (("single test (primary)", 1), ("strictest Holm step (secondary)", 3)):
            crit = stats.t.ppf(1 - .025 / m, K * R - 1)
            power = np.array([np.mean((g + dev) / se > crit) for g in grid])
            r[label] = {"power_at": {f"{g:.3f}": round(float(np.mean((g + dev) / se > crit)), 3) for g in (.01, .015, .02, .025, .03)},
                        "difference_detected_with_80_percent_power": round(float(grid[np.argmax(power >= .8)]), 4)}
        out[name] = r
    text = json.dumps(out, indent=1)
    print(text, f"\n{time.time() - t0:.0f}s")
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
