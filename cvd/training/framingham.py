"""One run = one model on one outer fold of one seed. Finished runs are skipped on restart."""
import copy
import hashlib
import itertools
import json
import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from torch.nn import functional as F

from cvd.data import framingham as data
from cvd.graphs.knn import build_neighbours
from cvd.models.framingham import RiskNet


def config_hash(cfg, name):
    """Covers everything that can change this run's predictions."""
    e = cfg["evaluation"]
    part = {"dataset": cfg["dataset"], "network": cfg["network"], "model": cfg["models"][name],
            "outer_folds": e["outer_folds"], "inner_val_fraction": e["inner_val_fraction"]}
    return hashlib.sha256(json.dumps(part, sort_keys=True).encode()).hexdigest()[:16]


def grid(spec):
    keys = list(spec["grid"])
    return [dict(zip(keys, v)) for v in itertools.product(*spec["grid"].values())]


def fit_sklearn(spec, hp, Xtr, ytr, seed):
    cw = "balanced" if spec["imbalance"] == "class_weight" else None
    model = {
        "logreg": lambda: LogisticRegression(max_iter=5000, class_weight=cw, **hp),
        "random_forest": lambda: RandomForestClassifier(500, class_weight=cw, random_state=seed, n_jobs=1, **hp),
        "grad_boosting": lambda: HistGradientBoostingClassifier(max_iter=200, early_stopping=False,
                                                                class_weight=cw, random_state=seed, **hp),
    }[spec["kind"]]()
    return model.fit(Xtr, ytr)


class NetworkRunner:
    """Trains on training patients; held-out patients are attached to the training graph one set at a time."""

    def __init__(self, spec, hp, net, Xtr, seed):
        torch.manual_seed(seed)
        self.graph, self.k, self.Xtr = spec.get("graph", False), hp.get("k"), Xtr
        self.model = RiskNet(Xtr.shape[1], net, spec.get("encoder"), self.graph,
                             spec.get("fusion"), spec.get("repeats", 1))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=net["lr"], weight_decay=hp["weight_decay"])
        self.net = net

    def inputs(self, X):
        """Tensors for held-out rows X, or for the training rows when X is None."""
        held = np.empty((0, self.Xtr.shape[1])) if X is None else X
        if not self.graph:
            return torch.tensor(self.Xtr if X is None else X, dtype=torch.float), None, 0
        x = torch.tensor(np.vstack([self.Xtr, held]), dtype=torch.float)
        nbr = torch.tensor(build_neighbours(self.Xtr, held, self.k))
        return x, nbr, 0 if X is None else len(self.Xtr)

    @torch.no_grad()
    def predict(self, X):
        self.model.eval()
        x, nbr, start = self.inputs(X)
        logit, w = self.model(x, nbr)
        return logit[start:].double().numpy(), None if w is None else w[start:].numpy()

    def fit(self, ytr, Xva, yva, pos_weight):
        ytr, yva = torch.tensor(ytr, dtype=torch.float), torch.tensor(yva, dtype=torch.float)
        pw = torch.tensor(float(pos_weight))
        x, nbr, _ = self.inputs(None)
        xv, nv, sv = self.inputs(Xva)
        best, best_state, best_epoch, history = np.inf, None, 0, []
        for epoch in range(1, self.net["max_epochs"] + 1):
            self.model.train()
            self.opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(self.model(x, nbr)[0], ytr, pos_weight=pw)
            loss.backward()
            self.opt.step()
            self.model.eval()
            with torch.no_grad():
                vloss = F.binary_cross_entropy_with_logits(self.model(xv, nv)[0][sv:], yva, pos_weight=pw).item()
            if not np.isfinite(vloss):
                raise RuntimeError("validation loss is not finite")
            history.append((epoch, loss.item(), vloss))
            if vloss < best:
                best, best_epoch, best_state = vloss, epoch, copy.deepcopy(self.model.state_dict())
            elif epoch - best_epoch >= self.net["patience"]:
                break
        self.model.load_state_dict(best_state)
        self.best_epoch, self.history = best_epoch, history
        return self


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[1:][np.argmax((tpr - fpr)[1:])])  # thr[0] is infinity


def run_one(cfg, name, seed, fold, X, y, info, out):
    out = Path(out) / "runs" / name / f"seed{seed}_fold{fold}"
    done, h = out / "run.json", config_hash(cfg, name)
    if done.exists():
        old = json.loads(done.read_text())
        if (old["config_hash"], old["data_sha256"]) != (h, info["sha256"]):
            raise RuntimeError(f"{out} was made with another configuration or data file; use a new output folder")
        return "skipped"
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    t0, spec, ds, ev = time.time(), cfg["models"][name], cfg["dataset"], cfg["evaluation"]
    if spec.get("graph") and spec["imbalance"] == "smote":
        raise ValueError("synthetic patients must not become graph nodes; use class_weight")

    parts = data.split(y, seed, fold, ev["outer_folds"], ev["inner_val_fraction"])
    prep = data.make_preprocessor(ds).fit(X.iloc[parts["train"]])
    Xtr, Xva = (prep.transform(X.iloc[parts[p]]) for p in ("train", "val"))
    ytr, yva = y[parts["train"]], y[parts["val"]]
    run_seed = seed * 100 + fold
    if spec["imbalance"] == "smote":
        Xtr, ytr = data.smote_training_rows(Xtr, ytr, ds, run_seed)
    pos_weight = (ytr == 0).sum() / (ytr == 1).sum() if spec["imbalance"] == "class_weight" else 1.0

    # Model selection uses the validation patients only.
    tried, best = [], None
    for hp in grid(spec):
        if spec["kind"] == "network":
            m = NetworkRunner(spec, hp, cfg["network"], Xtr, run_seed).fit(ytr, Xva, yva, pos_weight)
            score_fn = m.predict
        else:
            m = fit_sklearn(spec, hp, Xtr, ytr, run_seed)
            def score_fn(A, m=m):
                p = np.clip(m.predict_proba(A)[:, 1], 1e-7, 1 - 1e-7)
                return np.log(p / (1 - p)), None
        s = score_fn(Xva)[0]
        auc = roc_auc_score(yva, s)
        tried.append({**hp, "val_auroc": float(auc)})
        if best is None or auc > best[0]:
            best = (auc, hp, m, score_fn, s)
    _, hp, model, score_fn, s_val = best

    # Platt scaling and the decision threshold are also fitted on validation patients only.
    platt = LogisticRegression(C=1e6).fit(s_val[:, None], yva)
    calibrate = lambda s: platt.predict_proba(s[:, None])[:, 1]
    threshold = youden_threshold(yva, calibrate(s_val))

    # The outer fold is transformed and scored here, once.
    s_test, w = score_fn(prep.transform(X.iloc[parts["test"]]))
    p_test = calibrate(s_test)
    if not np.isfinite(p_test).all():
        raise RuntimeError("non-finite predictions")
    pred = pd.DataFrame({"row_id": parts["test"], "y_true": y[parts["test"]], "score": s_test,
                         "prob_uncalibrated": 1 / (1 + np.exp(-s_test)), "prob": p_test,
                         "y_pred": (p_test >= threshold).astype(int)})
    if w is not None:
        pred["w_graph"], pred["w_features"] = w[:, 0], w[:, 1]
    pred.to_csv(out / "predictions.csv", index=False)
    np.savez(out / "split.npz", **parts)
    joblib.dump({"preprocessor": prep, "platt": platt}, out / "preprocessing.joblib")
    n_params = None
    if spec["kind"] == "network":
        torch.save(model.model.state_dict(), out / "checkpoint.pt")
        pd.DataFrame(model.history, columns=["epoch", "train_loss", "val_loss"]).to_csv(out / "history.csv", index=False)
        n_params = sum(p.numel() for p in model.model.parameters())
    else:
        joblib.dump(model, out / "checkpoint.joblib")
    meta = {"model": name, "seed": seed, "fold": fold, "config_hash": h, "data_sha256": info["sha256"],
            "data_verified": info["verified_against_expected"], "chosen": hp, "grid": tried,
            "threshold": threshold, "platt_slope": float(platt.coef_[0, 0]), "n_parameters": n_params,
            "best_epoch": getattr(model, "best_epoch", None), "seconds": round(time.time() - t0, 2),
            "n": {k: len(v) for k, v in parts.items()}, "n_training_rows_after_smote": len(ytr),
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}}
    # run.json is written last and atomically, so an interrupted run is never mistaken for a finished one.
    tmp = out / "run.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, done)
    return "ran"
