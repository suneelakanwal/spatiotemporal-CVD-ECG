"""Framingham loading, partitioning, training-only preprocessing and test-time perturbations."""
import hashlib

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.model_selection import StratifiedKFold

from cvd.data import outcome


def feature_names(ds):
    return ds["continuous"] + ds["ordinal"] + ds["binary"]


def load(path, ds):
    """Read the CSV and stop on any mismatch. There is no fallback to generated data or labels."""
    df = pd.read_csv(path)
    cols, target = feature_names(ds), ds["target"]
    if set(cols) & (outcome.AFTER_BASELINE | {target}):
        raise ValueError(f"used as a predictor but known only after baseline: {sorted(set(cols) & (outcome.AFTER_BASELINE | {target}))}")
    labels = [target] + [ds[k] for k in ("original_label", "status") if k in ds]
    if set(df.columns) != set(cols + labels):
        raise ValueError(f"unexpected columns: {sorted(set(df.columns) ^ set(cols + labels))}")
    if df[target].isna().any() or set(df[target].unique()) != {0, 1}:
        raise ValueError(f"{target} must contain only 0 and 1, both present, none missing")
    for c in ds["binary"]:
        if not set(df[c].dropna().unique()) <= {0, 1}:
            raise ValueError(f"{c} is not binary")
    if "original_label" in ds:
        outcome.check_labels(df[ds["original_label"]], df[target], df[ds["status"]])
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    exp = ds.get("expected")
    if exp:
        problems = [f"sha256 {digest}"] if exp.get("sha256", digest) != digest else []
        if len(df) != exp["rows"]:
            problems.append(f"rows {len(df)} != {exp['rows']}")
        if int(df[target].sum()) != exp["events"]:
            problems.append(f"events {int(df[target].sum())} != {exp['events']}")
        if "original_events" in exp and int(df[ds["original_label"]].sum()) != exp["original_events"]:
            problems.append("original label count differs")
        for c in cols:
            if int(df[c].isna().sum()) != exp["missing"].get(c, 0):
                problems.append(f"missing {c}: {int(df[c].isna().sum())} != {exp['missing'].get(c, 0)}")
        for c, m in exp["means"].items():
            if abs(df[c].mean() - m) > 1e-5:
                problems.append(f"mean {c}: {df[c].mean():.6f} != {m}")
        if problems:
            raise ValueError("this is not the expected Framingham file: " + "; ".join(problems))
    info = {
        "sha256": digest,
        "rows": len(df), "events": int(df[target].sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing": {c: int(n) for c, n in df[cols].isna().sum().items() if n},
        "verified_against_expected": bool(exp),
    }
    if ds.get("unknown_outcome") == "exclude":
        # CHD follow-up ended before ten years without an event: the outcome is unknown, so it is never counted as "no".
        # These patients take no part in any split. They are returned separately for the sensitivity analyses.
        unknown = (df[ds["status"]] == outcome.ENDED).to_numpy()
        info["unknown_outcome"] = df.loc[unknown, cols].astype(float)
        df = df[~unknown].reset_index(drop=True)
        info["analysed"], info["analysed_events"] = len(df), int(df[target].sum())
    if "status" in ds:
        info["status"] = df[ds["status"]].to_numpy()  # for sensitivity analyses of test results only; never a predictor
    return df[cols].astype(float), df[target].to_numpy(int), info


def outer_split(y, seed, fold, n_folds):
    """Row indices (training, test) of one outer fold."""
    train, test = list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))[fold]
    if set(train) & set(test) or len(train) + len(test) != len(y):
        raise RuntimeError("partitions overlap or do not cover the cohort")
    return train, test


class Preprocessor:
    """Imputation and scaling. Everything is learned in `fit`, which must only receive training patients."""

    def __init__(self, ds, imputation="simple", scaling="standard"):
        if imputation not in ("simple", "iterative") or scaling not in ("standard", "robust"):
            raise ValueError((imputation, scaling))
        self.ds, self.imputation, self.scaling = ds, imputation, scaling
        self.cols, self.n_cont = feature_names(ds), len(ds["continuous"])

    def fit(self, X):
        # Every missing cigarette count in this cohort belongs to a smoker, and the overall median is 0,
        # so the median is taken within smoking status.
        self.cigs_ = X.groupby("currentSmoker")["cigsPerDay"].median()
        X = self._cigs(X)
        self.fill_ = pd.concat([X[self.ds["continuous"]].median(),
                                X[self.ds["ordinal"] + self.ds["binary"]].mode().iloc[0]])
        if self.imputation == "iterative":
            self.iterative_ = IterativeImputer(random_state=0, max_iter=20, tol=1e-2).fit(X[self.cols])
        self.low_, self.high_ = X[self.cols].min(), X[self.cols].max()
        F = self.impute(X)
        self.mean_, self.sd_ = F.mean(), F.std(ddof=0).replace(0, 1)
        self.centre_, self.scale_ = self.mean_, self.sd_
        if self.scaling == "robust":                     # median and interquartile range, as in the manuscript
            self.centre_, self.scale_ = F.median(), (F.quantile(.75) - F.quantile(.25)).replace(0, 1)
        c = F[self.ds["continuous"]]
        self.q05_, self.q95_ = c.quantile(.05), c.quantile(.95)
        return self

    def _cigs(self, X):
        return X.assign(cigsPerDay=X["cigsPerDay"].fillna(X["currentSmoker"].map(self.cigs_)))

    def impute(self, X):
        """Complete values in original units."""
        X = self._cigs(X)[self.cols]
        if self.imputation == "iterative":
            F = pd.DataFrame(self.iterative_.transform(X), columns=self.cols, index=X.index)
            F = F.clip(self.low_, self.high_, axis=1)
            d = self.ds["ordinal"] + self.ds["binary"]
            F[d] = F[d].round()
            return X.fillna(F)
        return X.fillna(self.fill_)

    def transform(self, X):
        """Model inputs: z-scores, or robust scores."""
        return ((self.impute(X) - self.centre_) / self.scale_).to_numpy()

    def similarity_space(self, X, metric):
        """Coordinates and scikit-learn metric used to find similar patients."""
        if metric == "euclidean":
            return self.transform(X), "euclidean"
        if metric != "gower":
            raise ValueError(metric)
        F, c, o, b = self.impute(X), self.ds["continuous"], self.ds["ordinal"], self.ds["binary"]
        cont = ((F[c] - self.q05_) / (self.q95_ - self.q05_).replace(0, 1)).clip(0, 1)
        span = (self.high_[o] - self.low_[o]).replace(0, 1)
        return np.hstack([cont, ((F[o] - self.low_[o]) / span).clip(0, 1), F[b]]) / len(self.cols), "manhattan"


def plain_smote_training_rows(Z, y, seed):
    """SMOTE as published: every column is interpolated, so a synthetic patient can have a fractional sex or education."""
    return SMOTE(random_state=seed).fit_resample(Z, y)


def smote_training_rows(Z, y, ds, seed):
    """Oversample training rows. Discrete columns only take observed values."""
    discrete = list(range(len(ds["continuous"]), Z.shape[1]))
    return SMOTENC(categorical_features=discrete, random_state=seed).fit_resample(Z, y)


def perturbations(X_test, sd, cfg, seed):
    """Degraded copies of the test inputs. `sd` holds training SDs. Identical for every model."""
    out, cont = {}, list(cfg["dataset"]["continuous"])
    for j, s in enumerate(cfg["robustness"]["noise_sd"]):
        rng = np.random.default_rng([seed, 1, j])
        P = X_test.copy()
        P[cont] = P[cont] + s * rng.normal(size=(len(P), len(cont))) * sd[cont].to_numpy()
        P["cigsPerDay"] = P["cigsPerDay"].clip(lower=0).where(P["currentSmoker"] == 1, X_test["cigsPerDay"])
        out[f"noise_{s}"] = P
    for j, m in enumerate(cfg["robustness"]["missing_fraction"]):
        rng = np.random.default_rng([seed, 2, j])
        out[f"missing_{m}"] = X_test.mask(rng.random(X_test.shape) < m)
    return out
