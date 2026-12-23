"""Power and interval coverage for paired macro-AUROC comparisons on PTB-XL fold 10. SIMULATED model scores only.

    python scripts/check_ptbxl_power.py /folder/with/the/official/tables --out reports/ptbxl_revision/power.json

The real labels and patient numbers of fold 10 give the design (class sizes, several recordings per patient). Scores are
artificial normal numbers, so the true AUROC is known exactly. The interval is the 95% percentile interval of a
bootstrap that draws PATIENTS. It describes the uncertainty from the test patients for models already trained; it does
not include the variation between training runs, which the study must measure with several seeds.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd.data import ptbxl  # noqa: E402

AUC, SHARED_BY_PATIENT, DRAWS = 0.90, 0.3, 500


def macro_auroc(Y, s, W):
    """Macro AUROC for every row of bootstrap weights W [draws, recordings]. Scores have no ties."""
    out = 0
    for c in range(5):
        o = np.argsort(s[:, c])
        w, y = W[:, o], Y[o, c]
        neg, pos = w * (1 - y), w * y
        out = out + (pos * np.cumsum(neg, 1)).sum(1) / (pos.sum(1) * neg.sum(1)) / 5
    return out


def one(i, Y, who, corr):
    r = np.random.default_rng([i, int(100 * corr)])
    P = who.max() + 1

    def noise():
        return np.sqrt(SHARED_BY_PATIENT) * r.normal(size=(P, 5))[who] + np.sqrt(1 - SHARED_BY_PATIENT) * r.normal(size=Y.shape)
    common, signal = noise(), np.sqrt(2) * norm.ppf(AUC) * Y
    a, b = (signal + np.sqrt(corr) * common + np.sqrt(1 - corr) * noise() for _ in range(2))
    W = np.vstack([np.ones(P), r.multinomial(P, np.full(P, 1 / P), size=DRAWS)])[:, who].astype(np.float32)
    A, B = macro_auroc(Y, a, W), macro_auroc(Y, b, W)
    q = lambda v: np.quantile(v[1:], [.025, .975])
    return A[0], *q(A), (A - B)[0], *q(A - B), (A - B)[1:].std()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tables")
    ap.add_argument("--simulations", type=int, default=600)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    db, mapping = ptbxl.tables(a.tables)
    test = ptbxl.split(db)["test"]
    Y, who = ptbxl.superclasses(db, mapping)[test], np.unique(db.patient_id.iloc[test], return_inverse=True)[1]
    out = {"recordings": len(Y), "patients": int(who.max() + 1), "simulations": a.simulations, "true_macro_auroc": AUC,
           "coverage_simulation_error": round(1.96 * np.sqrt(.95 * .05 / a.simulations), 4), "by_correlation_of_model_errors": {}}
    with ProcessPoolExecutor(a.jobs) as pool:
        for corr in (.5, .8, .95):
            m, lo, hi, d, dl, dh, se = np.array(list(pool.map(partial(one, Y=Y, who=who, corr=corr), range(a.simulations), chunksize=20))).T
            grid = np.arange(0, .0401, .00025)
            for_m = lambda k: np.array([np.mean((g + d) / se > norm.ppf(1 - .025 / k)) for g in grid])
            out["by_correlation_of_model_errors"][str(corr)] = {
                "coverage_macro_auroc_95": round(float(np.mean((lo < AUC) & (AUC < hi))), 4), "coverage_difference_95": round(float(np.mean((dl < 0) & (0 < dh))), 4),
                "typical_half_width_macro_auroc": round(float(np.mean(hi - lo) / 2), 4), "typical_half_width_difference": round(float(np.mean(dh - dl) / 2), 4),
                **{f"difference_with_80_percent_power_{n}": round(float(grid[np.argmax(for_m(k) >= .8)]), 4) for n, k in (("primary", 1), ("strictest_holm_step", 4))}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
