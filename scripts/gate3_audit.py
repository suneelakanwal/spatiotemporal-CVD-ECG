"""Gate 3, phases 2 and 3: check the real cohort file, splits and preprocessing. NO model is fitted.

    python -W ignore scripts/gate3_audit.py --data /outside/the/repo/framingham.csv --out audit.json

Writes summary counts only, never patient rows. Uses the verified code in cvd/ and compares it with
independent calculations. Stops at the first failed check.
"""
import argparse
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd import protocol  # noqa: E402
from cvd.data import framingham as data  # noqa: E402
from cvd.graphs.knn import build_neighbours  # noqa: E402
from cvd.training.framingham import prepare  # noqa: E402

# Plausible limits for an adult examination; a value outside is reported, not changed.
LIMITS = {"age": (18, 110), "cigsPerDay": (0, 100), "totChol": (80, 600), "sysBP": (70, 300), "diaBP": (30, 160),
          "BMI": (12, 70), "heartRate": (30, 220), "glucose": (30, 500)}


def check(ok, what):
    if not ok:
        raise SystemExit(f"FAILED: {what}")


def dataset(path, ds):
    raw = pd.read_csv(path)
    X, y, info = data.load(path, ds)
    names = data.feature_names(ds)
    check(list(X.columns) == names and len(names) == 15 and ds["target"] not in X, "15 predictors, target excluded")
    check((X.to_numpy() == raw[names].to_numpy(float))[raw[names].notna().to_numpy()].all() and (y == raw[ds["target"]]).all(), "loader keeps the file's values")
    check(not (os.stat(path).st_mode & 0o222), "the data file is read-only")
    check(ROOT not in Path(path).resolve().parents, "the data file is outside the repository")
    integers = [c for c in names if (raw[c].dropna() % 1 == 0).all()]
    # An identifier or an ordering that gives away the outcome would show up here.
    check(all(raw[c].nunique() < 0.5 * len(raw) for c in names), "no column looks like an identifier")
    check(not any(raw[c].is_monotonic_increasing or raw[c].is_monotonic_decreasing for c in names), "no column follows the row order")
    order = float(np.corrcoef(np.arange(len(y)), y)[0, 1])
    single = {c: float(max(raw.groupby(raw[c].isna())[ds["target"]].mean())) for c in names if raw[c].isna().any()}
    auc_like = {}
    for c in names:
        v = raw[c].fillna(raw[c].median()).rank()
        n1, n0 = y.sum(), (1 - y).sum()
        a = (v[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
        auc_like[c] = float(max(a, 1 - a))
    check(max(auc_like.values()) < 0.9, "no single predictor nearly reproduces the outcome")
    per_patient = raw[names].isna().sum(axis=1).value_counts().sort_index()
    return X, y, {
        **info, "columns_in_file": list(raw.columns), "dtypes": {c: str(t) for c, t in raw.dtypes.items()},
        "non_events": int((y == 0).sum()), "event_rate": float(y.mean()), "bytes": os.path.getsize(path),
        "summary": {c: {"min": float(raw[c].min()), "median": float(raw[c].median()), "max": float(raw[c].max()),
                        "missing": int(raw[c].isna().sum()), "distinct": int(raw[c].nunique()), "whole_numbers": c in integers} for c in names},
        "binary_counts": {c: int((raw[c] == 1).sum()) for c in ds["binary"]},
        "education_levels": {str(int(k)): int(v) for k, v in raw["education"].value_counts().sort_index().items()},
        "patients_by_number_missing": {str(k): int(v) for k, v in per_patient.items()},
        "duplicate_predictor_rows": int(raw.duplicated(names).sum()),
        "outside_plausible_limits": {c: int(((raw[c] < lo) | (raw[c] > hi)).sum()) for c, (lo, hi) in LIMITS.items()},
        "inconsistencies": {"systolic not above diastolic": int((raw.sysBP <= raw.diaBP).sum()),
                            "non-smoker with cigarettes": int(((raw.currentSmoker == 0) & (raw.cigsPerDay > 0)).sum()),
                            "smoker with zero cigarettes": int(((raw.currentSmoker == 1) & (raw.cigsPerDay == 0)).sum()),
                            "missing cigarettes in non-smokers": int((raw.cigsPerDay.isna() & (raw.currentSmoker == 0)).sum()),
                            "medication without hypertension": int(((raw.BPMeds == 1) & (raw.prevalentHyp == 0)).sum()),
                            "glucose of 200 or more without diabetes": int(((raw.glucose >= 200) & (raw.diabetes == 0)).sum())},
        "row_order_outcome_correlation": order, "highest_event_rate_among_missing": single,
        "largest_single_predictor_separation": max(auc_like.items(), key=lambda t: t[1])}


def splits(y, cfg):
    ev, n, rows, tested = cfg["evaluation"], len(y), [], {}
    pilot = [(s, f) for s in cfg["pilot"]["seeds"] for f in cfg["pilot"]["folds"]]
    for s in ev["seeds"]:
        seen = np.zeros(n, int)
        for f in range(ev["outer_folds"]):
            tr, te = data.outer_split(y, s, f, ev["outer_folds"])
            again = data.outer_split(y, s, f, ev["outer_folds"])
            check(np.array_equal(tr, again[0]) and np.array_equal(te, again[1]), "splits are repeatable")
            check(not set(tr) & set(te) and set(tr) | set(te) == set(range(n)), "outer training and test are disjoint and complete")
            seen[te] += 1
            row = {"seed": s, "fold": f, "in_pilot": (s, f) in pilot, "train": len(tr), "train_events": int(y[tr].sum()), "test": len(te),
                   "test_events": int(y[te].sum()), "test_ids_sha256": hashlib.sha256(np.sort(te).astype("<i8").tobytes()).hexdigest()[:16]}
            inner = np.zeros(len(tr), int)
            sizes = []
            for a, b in StratifiedKFold(ev["inner_folds"], shuffle=True, random_state=s * 100 + f).split(np.zeros(len(tr)), y[tr]):
                check(not set(a) & set(b) and not set(tr[a]) & set(te) and not set(tr[b]) & set(te), "inner folds exclude outer-test patients")
                inner[b] += 1
                sizes.append((len(a), int(y[tr][a].sum()), len(b), int(y[tr][b].sum())))
            check((inner == 1).all(), "each training patient is inner-validated once")
            row["inner_train"], row["inner_validation"] = sorted({v[0] for v in sizes}), sorted({v[2] for v in sizes})
            row["inner_validation_events"] = sorted({v[3] for v in sizes})
            rows.append(row)
        check((seen == 1).all(), "each patient is tested once per repeat")
        tested[s] = True
    a, b = (set(data.outer_split(y, *p, ev["outer_folds"])[1]) for p in pilot)
    return {"folds": rows, "pilot_test_overlap": len(a & b), "used_for_fitting_or_validation_in_the_pilot": n - len(a & b)}


def by_hand(X, ds):
    """Training statistics, calculated without the Preprocessor."""
    X = X.copy()
    smoker = X.currentSmoker == 1
    for g in (smoker, ~smoker):
        X.loc[g & X.cigsPerDay.isna(), "cigsPerDay"] = np.nanmedian(X.loc[g, "cigsPerDay"])
    fill = {c: np.nanmedian(X[c]) for c in ds["continuous"]}
    for c in ds["ordinal"] + ds["binary"]:
        v, k = np.unique(X[c].dropna(), return_counts=True)
        fill[c] = v[k.argmax()]
    F = X.fillna(fill)
    return pd.Series(fill), F.to_numpy().mean(0), F.to_numpy().std(0)


def preprocessing(X, y, cfg):
    ds, names, rows = cfg["dataset"], data.feature_names(cfg["dataset"]), []
    check("y" not in inspect.signature(data.Preprocessor.fit).parameters, "preprocessing takes no outcome")
    check(not {"y", "y_train", "labels"} & set(inspect.signature(build_neighbours).parameters), "graph construction takes no outcome")
    rng = np.random.default_rng(0)
    whole = data.Preprocessor(ds).fit(X)
    for s in cfg["pilot"]["seeds"]:
        for f in cfg["pilot"]["folds"]:
            tr, te = data.outer_split(y, s, f, cfg["evaluation"]["outer_folds"])
            Xo, yo = X.iloc[tr], y[tr]
            for i, (a, b) in enumerate(StratifiedKFold(cfg["evaluation"]["inner_folds"], shuffle=True, random_state=s * 100 + f).split(Xo, yo)):
                fit, held = Xo.iloc[a], Xo.iloc[b]
                check(not set(fit.index) & (set(held.index) | set(te)), "fitting rows exclude validation and test rows")
                wrecked = pd.DataFrame(rng.normal(1e4, 1e3, held.shape), index=held.index, columns=held.columns).assign(currentSmoker=1.0)
                out = {}
                for metric in ("gower", "euclidean"):
                    hp = {"metric": metric, "k": 20}
                    Z, _, G, m, [(Zv, Gv)], prep = prepare(cfg, "gat", hp, fit, yo[a], [held], 0)
                    fill, mean, sd = by_hand(fit, ds)
                    check(np.allclose(prep.fill_[names], fill[names]) and np.allclose(prep.mean_, mean) and np.allclose(prep.sd_, np.where(sd == 0, 1, sd)),
                          "imputation and scaling values equal those calculated by hand from the fitting rows")
                    check(np.isfinite(Z).all() and np.isfinite(Zv).all() and Z.shape[1] == 15, "15 complete inputs")
                    check(np.abs(Z.mean(0)).max() < 1e-9, "fitting rows are centred")
                    Z2, _, G2, _, _, _ = prepare(cfg, "gat", hp, fit, 1 - yo[a], [wrecked], 0)
                    check(np.array_equal(Z, Z2) and np.array_equal(G, G2), "corrupt held-out values and reversed outcomes change nothing for the fitting rows")
                    nbr = build_neighbours(G, Gv, 20, m)
                    n = len(G)
                    check(np.array_equal(nbr[:, 0], np.arange(n + len(Gv))) and nbr[:, 1:].max() < n, "neighbours are fitting patients only")
                    check(not (nbr[:, 1:] == np.arange(len(nbr))[:, None]).any(), "nobody is their own neighbour")
                    check(np.array_equal(nbr[:n], build_neighbours(G, prep.similarity_space(wrecked, metric)[0], 20, m)[:n]), "held-out patients do not change the fitting graph")
                    dist = cdist(np.vstack([G, Gv]), G, "cityblock" if m == "manhattan" else "euclidean")
                    used = np.take_along_axis(dist, nbr[:, 1:], 1)
                    dist[np.arange(n), np.arange(n)] = np.inf
                    # Distances are compared because equally distant neighbours are interchangeable.
                    check(np.allclose(np.sort(used, 1), np.sort(np.partition(dist, 20, 1)[:, :20], 1), atol=1e-7), "neighbours equal a brute-force search")
                    out[metric] = float(used.mean())
                sm, ys = data.smote_training_rows(Z, yo[a], ds, 0)
                valid = all(set(np.unique(sm[:, j].round(9))) <= set(np.unique(Z[:, j].round(9))) for j in range(len(ds["continuous"]), 15))
                check(np.array_equal(sm[:len(Z)], Z) and valid and ys.mean() == 0.5, "SMOTE extends the fitting rows with valid categories")
                rows.append({"seed": s, "outer_fold": f, "inner_fold": i, "fitting_rows": len(fit), "validation_rows": len(held),
                             "scaling_values_different_from_whole_cohort": int((~np.isclose(prep.mean_, whole.mean_, rtol=1e-9)).sum()),
                             "cigarettes_median_smokers": float(prep.cigs_[1.0])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/framingham.yaml"))
    X, y, d = dataset(a.data, cfg["dataset"])
    r = {"code_sha256": protocol.code_hash(), "config_sha256": protocol.sha(cfg), "dataset": d, "splits": splits(y, cfg),
         "preprocessing": preprocessing(X, y, cfg)}
    Path(a.out).write_text(json.dumps(r, indent=1))
    print("all checks passed")


if __name__ == "__main__":
    main()
