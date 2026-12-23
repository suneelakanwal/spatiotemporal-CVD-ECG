"""Is the cohort file a copy of the BioLINCC Framingham teaching data? No model; prints counts only.

    pip install pyreadr
    curl -LO https://cran.r-project.org/src/contrib/riskCommunicator_1.0.1.tar.gz && tar xzf riskCommunicator_1.0.1.tar.gz
    python scripts/check_provenance.py --data framingham.csv --teaching riskCommunicator/data/framingham.rda

The CRAN package riskCommunicator redistributes the complete teaching data (11,627 rows).
"""
import argparse
import json

import numpy as np
import pandas as pd
import pyreadr

NAMES = {"male": "SEX", "age": "AGE", "education": "educ", "currentSmoker": "CURSMOKE", "cigsPerDay": "CIGPDAY", "BPMeds": "BPMEDS",
         "prevalentStroke": "PREVSTRK", "prevalentHyp": "PREVHYP", "diabetes": "DIABETES", "totChol": "TOTCHOL", "sysBP": "SYSBP",
         "diaBP": "DIABP", "BMI": "BMI", "heartRate": "HEARTRTE", "glucose": "GLUCOSE"}

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--teaching", required=True)
ap.add_argument("--out")
a = ap.parse_args()
ours = pd.read_csv(a.data)
full = next(iter(pyreadr.read_r(a.teaching).values()))
first = full[full.PERIOD == 1]
base = first[first.PREVCHD == 0].reset_index(drop=True)
t = pd.DataFrame({k: base[v].astype(float) for k, v in NAMES.items()})
t["male"] = (base.SEX == 1).astype(float)
r = {"teaching_rows": len(full), "teaching_participants": int(full.RANDID.nunique()), "first_examination": len(first),
     "with_CHD_at_baseline": int((first.PREVCHD == 1).sum()), "without_CHD_at_baseline": len(base), "our_rows": len(ours)}

P = list(NAMES)
as_keys = lambda d: [tuple("NA" if pd.isna(v) else round(float(v), 4) for v in row) for row in d[P].to_numpy()]
mine, theirs = as_keys(ours), as_keys(t)
r["same_order"] = mine == theirs
lookup = {k: i for i, k in enumerate(theirs)}
r["teaching_profiles_unique"] = len(lookup) == len(theirs)
hit = np.array([lookup.get(k, -1) for k in mine])
r["our_patients_found_with_all_15_values_equal"] = int((hit >= 0).sum())
r["teaching_patients_matched"] = len(set(hit[hit >= 0]))
r["missing_values_by_column_equal"] = {c: bool(ours[c].isna().sum() == t[c].isna().sum()) for c in P}
if (hit >= 0).any():
    k = hit >= 0
    b, y = base.iloc[hit[k]], ours.TenYearCHD.to_numpy()[k]
    r["outcome_agreement"] = {}
    for event, clock in (("ANYCHD", "TIMECHD"), ("MI_FCHD", "TIMEMIFC"), ("HOSPMI", "TIMEMI"), ("CVD", "TIMECVD")):
        for days in (3650, 3652, 3653):
            z = ((b[event] == 1) & (b[clock] <= days)).to_numpy(int)
            r["outcome_agreement"][f"{event} within {days} days"] = {"events": int(z.sum()), "disagreements": int((z != y).sum())}
    # TIMECHD is the day of the first CHD event OR, without one, the day follow-up ended (death, loss, study end).
    r["label_equals_TIMECHD_below_cutoff_ignoring_ANYCHD"] = {
        str(d): int(((b.TIMECHD <= d).to_numpy(int) != y).sum()) for d in (3600, 3640, 3645, 3650, 3652, 3653, 3660, 3700)}
    r["largest_TIMECHD_with_label_1"], r["smallest_TIMECHD_with_label_0"] = float(b.TIMECHD[y == 1].max()), float(b.TIMECHD[y == 0].min())
    chd = b.ANYCHD.eq(1).to_numpy()
    died = (b.DEATH.eq(1) & (b.TIMEDTH == b.TIMECHD)).to_numpy()
    stroke = (b.STROKE.eq(1) & (b.TIMESTRK <= b.TIMECHD)).to_numpy()
    r["patients_labelled_1"] = {"total": int(y.sum()), "CHD event within the period": int((chd & (y == 1)).sum()),
                                "no CHD, follow-up ended by death": int((~chd & died & (y == 1)).sum()),
                                "of those, with a stroke": int((~chd & died & stroke & (y == 1)).sum()),
                                "no CHD, follow-up ended without death": int((~chd & ~died & (y == 1)).sum())}
    r["patients_labelled_0"] = {"total": int((y == 0).sum()), "CHD event later than the period": int((chd & (y == 0)).sum()),
                                "no CHD recorded": int((~chd & (y == 0)).sum())}
print(json.dumps(r, indent=1))
if a.out:
    open(a.out, "w").write(json.dumps(r, indent=1) + "\n")
