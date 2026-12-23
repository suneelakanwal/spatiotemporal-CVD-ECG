"""Load the private corrected file through the pipeline's own checks and count events per fold. Trains and scores nothing.

    python scripts/check_corrected_cohort.py --data framingham_corrected.csv --out reports/corrected_outcome/cohort_check.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd.data import outcome as oc  # noqa: E402
from cvd.data.framingham import load, outer_split  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
cfg = yaml.safe_load(open(ROOT / "configs/framingham_corrected.yaml"))
X, y, info = load(a.data, cfg["dataset"])
status, ev = info.pop("status"), cfg["evaluation"]
span = lambda v: [int(min(v)), int(max(v))]
test_events, groups, fit_events, inner_events, overlap = [], {oc.DIED: [], oc.ENDED: []}, [], [], 0
for s in ev["seeds"]:
    seen = np.zeros(len(y), int)
    for f in range(ev["outer_folds"]):
        tr, te = outer_split(y, s, f, ev["outer_folds"])
        seen[te] += 1
        test_events.append(y[te].sum())
        for g in groups:
            groups[g].append((status[te] == g).sum())
        for t, v in StratifiedKFold(ev["inner_folds"], shuffle=True, random_state=s * 100 + f).split(tr, y[tr]):
            overlap += len(set(tr[t]) & set(tr[v])) + len(set(tr[t]) & set(te)) + len(set(tr[v]) & set(te))
            fit_events.append(y[tr][t].sum())
            inner_events.append(y[tr][v].sum())
    if not (seen == 1).all():
        raise SystemExit("a patient is not tested exactly once per repeat")
q, n = y.mean(), len(y)
r = {"file": info, "predictors": list(X.columns), "event_rate": round(float(q), 5), "negatives_per_event": round(float((1 - q) / q), 2),
     "references_without_skill": {"auprc": round(float(q), 4), "brier": round(float(q * (1 - q)), 4), "accuracy_flagging_nobody": round(float(1 - q), 4)},
     "outer_folds": len(test_events), "inner_folds": len(inner_events), "patients_shared_between_partitions": int(overlap),
     "events_per_outer_test_fold": span(test_events), "events_per_inner_validation_fold": span(inner_events), "events_per_inner_fitting_set": span(fit_events),
     "early_deaths_per_outer_test_fold": span(groups[oc.DIED]), "unknown_status_per_outer_test_fold": span(groups[oc.ENDED]),
     "events_missed_per_test_fold_at_80_percent_sensitivity": round(float(np.mean(test_events) * .2), 1),
     "event_rate_if_all_unknown_patients_had_chd": round(float((y.sum() + (status == oc.ENDED).sum()) / n), 5)}
text = json.dumps(r, indent=1)
print(text)
Path(a.out).write_text(text + "\n")
