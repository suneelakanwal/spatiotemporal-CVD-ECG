"""Framingham loading, partitioning and training-only preprocessing."""
import hashlib

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def feature_names(ds):
    return ds["continuous"] + ds["ordinal"] + ds["binary"]


def load(path, ds):
    """Read the CSV and stop on any mismatch. There is no fallback to generated data or labels."""
    df = pd.read_csv(path)
    cols, target = feature_names(ds), ds["target"]
    if set(df.columns) != set(cols + [target]):
        raise ValueError(f"unexpected columns: {sorted(set(df.columns) ^ set(cols + [target]))}")
    if df[target].isna().any() or set(df[target].unique()) != {0, 1}:
        raise ValueError(f"{target} must contain only 0 and 1, both present, none missing")
    for c in ds["binary"]:
        if not set(df[c].dropna().unique()) <= {0, 1}:
            raise ValueError(f"{c} is not binary")
    exp = ds.get("expected")
    if exp:
        problems = []
        if len(df) != exp["rows"]:
            problems.append(f"rows {len(df)} != {exp['rows']}")
        if int(df[target].sum()) != exp["events"]:
            problems.append(f"events {int(df[target].sum())} != {exp['events']}")
        for c in cols:
            if int(df[c].isna().sum()) != exp["missing"].get(c, 0):
                problems.append(f"missing {c}: {int(df[c].isna().sum())} != {exp['missing'].get(c, 0)}")
        for c, m in exp["means"].items():
            if abs(df[c].mean() - m) > 1e-5:
                problems.append(f"mean {c}: {df[c].mean():.6f} != {m}")
        if problems:
            raise ValueError("this is not the expected Framingham file: " + "; ".join(problems))
    info = {
        "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
        "rows": len(df), "events": int(df[target].sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing": {c: int(n) for c, n in df[cols].isna().sum().items() if n},
        "verified_against_expected": bool(exp),
    }
    return df[cols].astype(float), df[target].to_numpy(int), info


def split(y, seed, fold, n_folds, val_fraction):
    """Row indices for inner-training, inner-validation and outer-test patients."""
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    outer_train, test = list(skf.split(np.zeros(len(y)), y))[fold]
    train, val = train_test_split(outer_train, test_size=val_fraction,
                                  stratify=y[outer_train], random_state=seed * 100 + fold)
    parts = {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}
    if sum(map(len, parts.values())) != len(y) or len(np.unique(np.concatenate(list(parts.values())))) != len(y):
        raise RuntimeError("partitions overlap or do not cover the cohort")
    return parts


class SmokerCigsImputer(BaseEstimator, TransformerMixin):
    """Fill missing cigsPerDay from the median of patients with the same smoking status.

    In this cohort every missing value belongs to a smoker, while the overall median is 0.
    """

    def fit(self, X, y=None):
        self.medians_ = X.groupby("currentSmoker")["cigsPerDay"].median()
        return self

    def transform(self, X):
        return X.assign(cigsPerDay=X["cigsPerDay"].fillna(X["currentSmoker"].map(self.medians_)))


def make_preprocessor(ds):
    """Unfitted. The caller fits it on inner-training rows only."""
    return make_pipeline(SmokerCigsImputer(), ColumnTransformer([
        ("continuous", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ds["continuous"]),
        ("discrete", make_pipeline(SimpleImputer(strategy="most_frequent"), StandardScaler()),
         ds["ordinal"] + ds["binary"]),
    ]))


def smote_training_rows(X, y, ds, seed):
    """Oversample already-partitioned training rows. Discrete columns only take observed values."""
    discrete = list(range(len(ds["continuous"]), X.shape[1]))
    return SMOTENC(categorical_features=discrete, random_state=seed).fit_resample(X, y)
