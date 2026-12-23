"""Audit of the TenYearCHD label against the original Framingham event fields. No model; the CSV is only read.

    pip install pyreadr
    curl -LO https://cran.r-project.org/src/contrib/riskCommunicator_1.0.1.tar.gz && tar xzf riskCommunicator_1.0.1.tar.gz
    curl -Lo second.csv https://huggingface.co/datasets/PriscilaRubim/Framingham/resolve/main/Framingham_Data.csv
    python scripts/audit_outcome_label.py --data framingham.csv --teaching riskCommunicator/data/framingham.rda \
        --second second.csv --out reports/label_audit/counts.json

Optional: --other-copy NAME=FILE.rda (repeatable) compares labels in other public versions of the CSV.
Output holds counts only. No patient-level row is written anywhere.
"""
import argparse
import hashlib
import itertools
import json

import numpy as np
import pandas as pd
import pyreadr

LIMIT = 3650
NAMES = {"male": "SEX", "age": "AGE", "education": "educ", "currentSmoker": "CURSMOKE", "cigsPerDay": "CIGPDAY", "BPMeds": "BPMEDS",
         "prevalentStroke": "PREVSTRK", "prevalentHyp": "PREVHYP", "diabetes": "DIABETES", "totChol": "TOTCHOL", "sysBP": "SYSBP",
         "diaBP": "DIABP", "BMI": "BMI", "heartRate": "HEARTRTE", "glucose": "GLUCOSE"}
EVENTS = {"ANGINA": "TIMEAP", "HOSPMI": "TIMEMI", "MI_FCHD": "TIMEMIFC", "ANYCHD": "TIMECHD", "STROKE": "TIMESTRK", "CVD": "TIMECVD", "DEATH": "TIMEDTH"}
# Printed in BioLINCC's documentation (2021a): counts over all examinations, and example participants.
PUBLISHED_COUNTS = [("SEX", 1, 5022), ("SEX", 2, 6605), ("PERIOD", 1, 4434), ("PERIOD", 2, 3930), ("PERIOD", 3, 3263), ("BPMEDS", 0, 10090),
                    ("BPMEDS", 1, 944), ("CURSMOKE", 0, 6598), ("CURSMOKE", 1, 5029), ("DIABETES", 0, 11097), ("DIABETES", 1, 530), ("PREVAP", 0, 11000),
                    ("PREVAP", 1, 627), ("PREVCHD", 0, 10785), ("PREVCHD", 1, 842), ("PREVMI", 0, 11253), ("PREVMI", 1, 374), ("PREVSTRK", 0, 11475),
                    ("PREVSTRK", 1, 152), ("PREVHYP", 0, 6283), ("PREVHYP", 1, 5344)]
PUBLISHED_EXAMPLES = [(95148, 1, 52, 2, 0, 1, 3607), (95148, 2, 58, 2, 0, 1, 3607), (95148, 3, 64, 2, 1, 1, 3607), (477082, 1, 38, 1, 0, 1, 1718),
                      (477082, 2, 44, 1, 1, 1, 1718), (1140225, 1, 58, 2, 0, 0, 8766), (1140225, 2, 64, 2, 0, 0, 8766), (1140225, 3, 69, 2, 0, 0, 8766),
                      (11263, 1, 43, 2, None, 1, 5719), (11263, 2, 49, 2, None, 1, 5719), (11263, 3, 55, 2, None, 1, 5719),
                      (12629, 1, 63, 2, None, 0, 8766), (9069458, 1, 42, 2, None, 0, 8766), (9069458, 3, 54, 2, None, 0, 8766)]
# None: PREVCHD is not printed for that example.
n = lambda m: int(np.asarray(m).sum())
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def keys(d, cols):
    return [tuple("NA" if pd.isna(v) else round(float(v), 4) for v in row) for row in d[cols].to_numpy()]


def source_fidelity(full, second_path):
    r = {"published_counts_checked": len(PUBLISHED_COUNTS), "published_counts_equal": sum(n(full[c] == v) == k for c, v, k in PUBLISHED_COUNTS)}
    look = full.set_index(["RANDID", "PERIOD"])
    r["published_example_rows_checked"] = len(PUBLISHED_EXAMPLES)
    r["published_example_rows_equal"] = sum(all(want is None or int(look.loc[(i, p), c]) == want for c, want in
                                                zip(["AGE", "SEX", "PREVCHD", "MI_FCHD", "TIMEMIFC"], v)) for i, p, *v in PUBLISHED_EXAMPLES)
    s = pd.read_csv(second_path).set_index(["RANDID", "PERIOD"]).sort_index()
    f = look.sort_index()
    r["second_copy"] = {"sha256": sha(second_path), "rows": len(s), "same_patients_and_examinations": bool(len(s) == len(f) and (s.index == f.index).all()),
                        "fields_compared": f.shape[1], "fields_with_any_difference": [c for c in f if not np.allclose(s[c].astype(float), f[c].astype(float), equal_nan=True)]}
    return r


def meaning_of_timechd(b):
    """What does TIMECHD hold? Tested on the data, not taken from the documentation alone."""
    chd, other = b[b.ANYCHD == 1], b[b.ANYCHD == 0]
    parts = np.minimum.reduce([np.where(chd[e] == 1, chd[t], np.inf) for e, t in EVENTS.items() if e in ("ANGINA", "HOSPMI", "MI_FCHD")])
    return {"patients_with_ANYCHD_1": len(chd), "patients_with_ANYCHD_0": len(other),
            "a_CHD_component_occurs_without_ANYCHD": n((other[["ANGINA", "HOSPMI", "MI_FCHD"]] == 1).any(axis=1)),
            "ANYCHD_1: TIMECHD later than a recorded component": n(chd.TIMECHD > parts),
            "ANYCHD_1: component date equal to TIMECHD": n(chd.TIMECHD == parts),
            "ANYCHD_1: no dated component, or TIMECHD earlier (silent MI, unstable angina)": n(chd.TIMECHD < parts),
            "ANYCHD_0 and died: TIMECHD equals day of death": n((other.DEATH == 1) & (other.TIMECHD == other.TIMEDTH)),
            "ANYCHD_0 and died: TIMECHD differs from day of death": n((other.DEATH == 1) & (other.TIMECHD != other.TIMEDTH)),
            "ANYCHD_0 and alive: TIMECHD equals end of follow-up": n((other.DEATH == 0) & (other.TIMECHD == other.TIMEDTH)),
            "ANYCHD_0 and alive: TIMECHD differs from end of follow-up": n((other.DEATH == 0) & (other.TIMECHD != other.TIMEDTH)),
            "largest_TIMECHD": float(b.TIMECHD.max())}


def cumulative_incidence(b, days):
    """Aalen-Johansen estimate of CHD by `days`, with death as a competing event and loss as censoring."""
    kind = np.where(b.ANYCHD == 1, 1, np.where((b.DEATH == 1) & (b.TIMEDTH <= b.TIMECHD), 2, 0))
    surv, cif, t = 1.0, 0.0, b.TIMECHD.to_numpy()
    for u in np.unique(t[(kind > 0) & (t <= days)]):
        at_risk = n(t >= u)
        cif += surv * n((t == u) & (kind == 1)) / at_risk
        surv *= 1 - n((t == u) & (kind > 0)) / at_risk
    return cif


def table(old, new):
    c = {f"existing_{i}_corrected_{j}": n((old == i) & (new == j)) for i in (1, 0) for j in (1, 0)}
    return c | {"disagreements": n(old != new), "agreement": float((old == new).mean())}


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "teaching", "second"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--other-copy", action="append", default=[])
    ap.add_argument("--out")
    a = ap.parse_args()
    before = sha(a.data)
    ours = pd.read_csv(a.data)
    old = ours.TenYearCHD.to_numpy()
    full = next(iter(pyreadr.read_r(a.teaching).values())).astype(float)
    r = {"csv_sha256": before, "ten_year_limit_days": LIMIT, "1_source_fidelity": source_fidelity(full, a.second)}

    # ---- who was eligible
    first = full[full.PERIOD == 1].reset_index(drop=True)
    prevalent = first.PREVCHD == 1
    base = first[~prevalent].reset_index(drop=True)
    r["2_eligibility"] = {
        "first_examination": len(first), "prevalent_CHD": n(prevalent), "free_of_CHD": len(base), "patients_in_csv": len(ours),
        "prevalent: ANYCHD is 1": n(first[prevalent].ANYCHD == 1), "prevalent: TIMECHD is 0": n(first[prevalent].TIMECHD == 0),
        "eligible: angina or MI already present": n((base.PREVAP == 1) | (base.PREVMI == 1)), "eligible: TIMECHD is 0": n(base.TIMECHD == 0),
        "eligible: smallest TIMECHD": float(base.TIMECHD.min()),
        "extra positives if prevalent patients were kept": n((first.ANYCHD == 1) & (first.TIMECHD <= LIMIT)) - n((base.ANYCHD == 1) & (base.TIMECHD <= LIMIT))}

    # ---- link the CSV to the source by all 15 predictors
    P = list(NAMES)
    t = pd.DataFrame({k: base[v] for k, v in NAMES.items()}).assign(male=(base.SEX == 1).astype(float))
    theirs, mine = keys(t, P), keys(ours, P)
    place = {k: i for i, k in enumerate(theirs)}
    hit = np.array([place.get(k, -1) for k in mine])
    r["3_link"] = {"predictor_profiles_unique_in_source": len(place) == len(theirs), "csv_patients_matched": n(hit >= 0), "same_order": mine == theirs}
    if (hit < 0).any() or len(set(hit)) != len(hit) or len(place) != len(theirs):
        raise SystemExit("the link is not one-to-one; labels cannot be compared")
    b = base.iloc[hit].reset_index(drop=True)
    r["4_meaning_of_TIMECHD"] = meaning_of_timechd(b)

    # ---- the comparison
    event = ((b.ANYCHD == 1) & (b.TIMECHD <= LIMIT)).to_numpy()
    new = event.astype(int)
    early = (b.TIMECHD <= LIMIT).to_numpy() & (b.ANYCHD == 0).to_numpy()
    died, stroke = (b.DEATH == 1).to_numpy() & (b.TIMEDTH == b.TIMECHD).to_numpy(), (b.STROKE == 1).to_numpy() & (b.TIMESTRK <= LIMIT).to_numpy()
    r["5_comparison"] = {
        "existing": {"positive": n(old == 1), "negative": n(old == 0)}, "corrected": {"positive": n(new == 1), "negative": n(new == 0)},
        "two_by_two": table(old, new),
        "genuine CHD within ten years": n(event), "died within ten years without CHD": n(early & died), "  of whom had a stroke within ten years": n(early & died & stroke),
        "CHD follow-up ended within ten years, no CHD, no death at that date": n(early & ~died),
        "  of whom known to be alive at ten years": n(early & ~died & (b.TIMEDTH > LIMIT).to_numpy()),
        "further deaths within ten years without CHD, labelled 0 (source dates conflict)": n((b.DEATH == 1) & (b.ANYCHD == 0) & (b.TIMEDTH <= LIMIT) & (b.TIMECHD > LIMIT)),
        "deaths without CHD during the whole 24 years": n((b.DEATH == 1) & (b.ANYCHD == 0)), "CHD after ten years": n((b.ANYCHD == 1) & (b.TIMECHD > LIMIT)),
        "no CHD and followed for ten years": n((b.ANYCHD == 0) & (b.TIMECHD > LIMIT)),
        "existing_positive_that_are_not_CHD_percent": 100 * n((old == 1) & ~event) / n(old == 1),
        "disagreements_that_are_early_deaths_or_losses": n((old != new) & early),
        "two_by_two_without_the_16_with_unknown_CHD_status": table(old[~(early & ~died)], new[~(early & ~died)])}
    lost = b[early & ~died]
    r["5_comparison"]["day CHD follow-up ended for these 16, smallest / median / largest"] = [float(lost.TIMECHD.min()), float(lost.TIMECHD.median()), float(lost.TIMECHD.max())]
    r["6_rates_percent"] = {"existing label": 100 * old.mean(), "corrected, the 16 counted as no CHD": 100 * new.mean(),
                            "corrected, the 16 excluded": 100 * new[~(early & ~died)].mean(), "cumulative incidence with death as competing event": 100 * cumulative_incidence(b, LIMIT)}
    r["7_choice_of_limit"] = {str(d): {"events": n((b.ANYCHD == 1) & (b.TIMECHD <= d)), "existing label differs from TIMECHD <= limit": n((b.TIMECHD <= d) != (old == 1))}
                              for d in (3640, 3650, 3652, 3653, 3660)}

    # ---- how was the column built? every simple rule is tried, not only the suspected one
    rules = {}
    for k in (1, 2, 3):
        for c in itertools.combinations(EVENTS, k):
            when = np.minimum.reduce([np.where(b[e] == 1, b[EVENTS[e]], np.inf) for e in c])
            rules[" or ".join(c) + " occurred by day 3650"] = n((when <= LIMIT) != (old == 1))
            rules[" or ".join(c) + " ever occurred"] = n(np.isfinite(when) != (old == 1))
    for e, c in EVENTS.items():
        rules[f"{c} <= 3650, event field ignored"] = n((b[c] <= LIMIT) != (old == 1))
    ranked = sorted(rules.items(), key=lambda v: v[1])
    r["8_construction"] = {"rules_tried": len(rules), "rules_with_no_disagreement": [k for k, v in ranked if v == 0], "best_ten": dict(ranked[:10]),
                           "largest TIMECHD with label 1": float(b.TIMECHD[old == 1].max()), "smallest TIMECHD with label 0": float(b.TIMECHD[old == 0].min())}

    # ---- can the CSV be corrected on its own?
    r["9_correction"] = {"csv_columns": list(ours.columns), "event_or_date_columns_in_csv": [c for c in ours if c in set(EVENTS) | set(EVENTS.values())],
                         "positive_labels_whose_cause_the_csv_does_not_show": n(old == 1)}
    r["10_other_public_copies"] = {}
    for item in a.other_copy:
        name, path = item.split("=", 1)
        o = next(iter(pyreadr.read_r(path).values()))
        o.columns = [c.lower() for c in o.columns]
        num = lambda c: pd.to_numeric(o[c].astype(str), errors="coerce")
        cols = ["age", "sysBP", "diaBP", "totChol", "BMI", "heartRate", "glucose", "cigsPerDay"]
        ix = {}
        for i, k in enumerate(keys(ours.assign(**{c: ours[c].astype(float) for c in cols}), cols)):
            ix.setdefault(k, []).append(i)
        k2 = keys(pd.DataFrame({c: num(c.lower()) for c in cols}), cols)
        pairs = [(ix[k][0], j) for j, k in enumerate(k2) if len(ix.get(k, [])) == 1]
        i, j = map(list, zip(*pairs))
        r["10_other_public_copies"][name] = {"rows": len(o), "positives": n(num("tenyearchd") == 1), "patients_matched": len(pairs),
                                             "labels_different_from_our_csv": n(num("tenyearchd").to_numpy()[j] != old[i])}
    if sha(a.data) != before:
        raise SystemExit("the CSV changed during the audit")
    r["csv_unchanged"] = True
    text = json.dumps(r, indent=1)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
