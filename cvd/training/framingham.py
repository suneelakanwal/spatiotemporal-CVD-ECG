"""Nested cross-validation in two separate steps.

select()    receives ONLY the outer-training patients. It tunes, calibrates and sets thresholds by
            inner cross-validation, then writes selection.json. The pilot uses this step alone.
run_test()  needs a frozen protocol and a manifest of every selection. It refits the chosen
            configuration on the outer-training patients and scores the outer test fold once.
"""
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
from sklearn.model_selection import StratifiedKFold
from torch.nn import functional as F

from cvd import protocol
from cvd.data import framingham as data
from cvd.graphs.knn import build_neighbours
from cvd.models.framingham import RiskNet
from cvd.training.manuscript import ManuscriptModel

GRAPH_MODEL = "gat"


def write_json(path, obj):
    """Atomic, so an interrupted run is never mistaken for a finished one."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def run_dir(out, name, seed, fold):
    return Path(out) / "runs" / name / f"seed{seed}_fold{fold}"


def run_hash(cfg, name):
    """Covers every setting that can change this model's selection or predictions."""
    e = cfg["evaluation"]
    return protocol.sha({"dataset": cfg["dataset"], "network": cfg["network"], "model": cfg["models"][name],
                         "graph_model": cfg["models"].get(GRAPH_MODEL), "manuscript": cfg.get("manuscript"), "robustness": cfg["robustness"],
                         **{k: e[k] for k in ("outer_folds", "inner_folds", "target_sensitivity", "target_specificity")}})


def candidates(spec):
    keys = list(spec["grid"])
    return [dict(zip(keys, v)) for v in itertools.product(*spec["grid"].values())]


def environment():
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((ln.split(":")[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), cpu)
    return {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform(), "cpu": cpu,
            "cpu_count": os.cpu_count(), "git_commit": protocol.git_commit(), "code_sha256": protocol.code_hash()}


# ---------------------------------------------------------------- one model, one training set

class SklearnModel:
    def __init__(self, spec, hp, seed):
        cw = "balanced" if spec["imbalance"] == "class_weight" else None
        self.model = {
            "logreg": lambda: LogisticRegression(max_iter=5000, class_weight=cw, **hp),
            "random_forest": lambda: RandomForestClassifier(500, class_weight=cw, random_state=seed, n_jobs=1, **hp),
            "grad_boosting": lambda: HistGradientBoostingClassifier(max_iter=200, early_stopping=False,
                                                                    class_weight=cw, random_state=seed, **hp),
        }[spec["kind"]]()
        self.n_parameters, self.epochs, self.history = None, None, []

    def fit(self, Z, y, S=None, validation=None, epochs=None):
        self.model.fit(Z, y)
        return self

    def score(self, Z, S=None):
        p = np.clip(self.model.predict_proba(Z)[:, 1], 1e-7, 1 - 1e-7)
        return np.log(p / (1 - p)), None

    def save(self, folder):
        joblib.dump(self.model, folder / "checkpoint.joblib")


class NetworkModel:
    def __init__(self, spec, hp, net, seed, metric=None):
        self.spec, self.hp, self.net, self.seed, self.metric = spec, hp, net, seed, metric
        self.graph = bool(spec.get("graph"))

    def _table(self, S_held):
        return torch.tensor(build_neighbours(self.S, S_held, self.hp["k"], self.metric,
                                             self.spec.get("neighbours", "knn"), self.seed))

    def _inputs(self, Z=None, S=None):
        """Training nodes alone, or training nodes followed by held-out rows Z."""
        if not self.graph:
            return torch.tensor(self.Z if Z is None else Z, dtype=torch.float), None, 0
        if Z is None:
            return torch.tensor(self.Z, dtype=torch.float), self._table(np.empty((0, self.S.shape[1]))), 0
        return torch.tensor(np.vstack([self.Z, Z]), dtype=torch.float), self._table(S), len(self.Z)

    def build(self, Z, S):
        self.Z, self.S = Z, S
        torch.manual_seed(self.seed)
        self.model = RiskNet(Z.shape[1], self.net, self.hp["dropout"], self.spec.get("encoder"), self.graph,
                             self.spec.get("fusion"), self.spec.get("repeats", 1))
        self.n_parameters = sum(p.numel() for p in self.model.parameters())
        return self

    def fit(self, Z, y, S=None, validation=None, epochs=None):
        """Early stopping on `validation` = (Z, S, y), or a fixed number of `epochs` for the final refit."""
        if (validation is None) == (epochs is None):
            raise ValueError("give either validation data or a fixed number of epochs")
        self.build(Z, S)
        weighted = self.spec["imbalance"] == "class_weight"
        pw = torch.tensor(float((y == 0).sum() / (y == 1).sum()) if weighted else 1.0)
        loss_of = lambda s, t: F.binary_cross_entropy_with_logits(s, t, pos_weight=pw)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.net["lr"], weight_decay=self.hp["weight_decay"])
        t = torch.tensor(y, dtype=torch.float)
        x, nbr, _ = self._inputs()
        if validation:
            xv, nv, start = self._inputs(validation[0], validation[1])
            tv = torch.tensor(validation[2], dtype=torch.float)
        best, state, self.epochs, self.history = np.inf, None, epochs, []
        for epoch in range(1, (epochs or self.net["max_epochs"]) + 1):
            self.model.train()
            opt.zero_grad()
            loss = loss_of(self.model(x, nbr)[0], t)
            loss.backward()
            opt.step()
            if not np.isfinite(loss.item()):
                raise RuntimeError("training loss is not finite")
            if not validation:
                self.history.append((epoch, loss.item(), None))
                continue
            self.model.eval()
            with torch.no_grad():
                v = loss_of(self.model(xv, nv)[0][start:], tv).item()
            self.history.append((epoch, loss.item(), v))
            if v < best:
                best, self.epochs, state = v, epoch, copy.deepcopy(self.model.state_dict())
            elif epoch - self.epochs >= self.net["patience"]:
                break
        if validation:
            if state is None:
                raise RuntimeError("validation loss was never finite")
            self.model.load_state_dict(state)
        return self

    @torch.no_grad()
    def score(self, Z, S=None):
        self.model.eval()
        x, nbr, start = self._inputs(Z, S)
        s, w = self.model(x, nbr)
        return s[start:].double().numpy(), None if w is None else w[start:].numpy()

    def save(self, folder):
        torch.save({"state": self.model.state_dict(), "hp": self.hp, "metric": self.metric}, folder / "checkpoint.pt")


def make_model(cfg, name, hp, seed):
    spec = cfg["models"][name]
    if spec["kind"] == "manuscript":
        return ManuscriptModel(spec, hp, cfg["manuscript"], seed)
    if spec["kind"] != "network":
        return SklearnModel(spec, hp, seed)
    return NetworkModel(spec, hp, cfg["network"], seed)


def prepare(cfg, name, hp, X_fit, y_fit, held, seed):
    """Fit preprocessing on X_fit only. Returns fit-set arrays, a transform for held-out rows, and the preprocessor."""
    spec, ds = cfg["models"][name], cfg["dataset"]
    prep = data.Preprocessor(ds, spec.get("imputation", "simple"), spec.get("scaling", "standard")).fit(X_fit)
    space = (lambda A: prep.similarity_space(A, hp["metric"])) if spec.get("graph") else (lambda A: (None, None))
    Z, y = prep.transform(X_fit), y_fit
    if spec["kind"] == "manuscript":
        # S holds the real patients, the only possible senders in the graph. Z holds the same rows, then any synthetic ones.
        S, held = Z, [prep.transform(A) for A in held]
        if spec["imbalance"] in ("smote", "smotenc"):
            Z, y = data.plain_smote_training_rows(Z, y, seed) if spec["imbalance"] == "smote" else data.smote_training_rows(Z, y, ds, seed)
            if not np.array_equal(Z[:len(S)], S):
                raise RuntimeError("synthetic rows must follow the real ones")
        return Z, y, S, "euclidean", [(A, A) for A in held], prep
    S, metric = space(X_fit)
    if spec["imbalance"] == "smote":
        if spec.get("graph"):
            raise ValueError("synthetic patients must not become graph nodes")
        Z, y = data.smote_training_rows(Z, y, ds, seed)
    return Z, y, S, metric, [(prep.transform(A), space(A)[0]) for A in held], prep


# ---------------------------------------------------------------- step 1: selection

def fit_calibration(y, score):
    """Platt scaling from inner out-of-fold scores: slope and intercept of P(y=1) on the log-odds scale."""
    platt = LogisticRegression(C=1e6).fit(np.asarray(score)[:, None], y)
    return float(platt.coef_[0, 0]), float(platt.intercept_[0])


def choose_thresholds(y, p, ev):
    """Three operating points, from inner out-of-fold probabilities. A patient is flagged when p >= threshold."""
    fpr, tpr, thr = (v[1:] for v in roc_curve(y, p, drop_intermediate=False))  # element 0 is "flag nobody"
    ok = np.flatnonzero(1 - fpr >= ev["target_specificity"])
    return {"youden": float(thr[np.argmax(tpr - fpr)]),
            "specificity_target": float(thr[ok[-1]]) if len(ok) else float(thr[0]),
            "sensitivity_target": float(thr[np.argmax(tpr >= ev["target_sensitivity"])])}


def select(cfg, name, seed, fold, X_train, y_train, data_sha, out):
    """Inner cross-validation on the outer-training patients, who are the only patients passed in."""
    folder, h = run_dir(out, name, seed, fold), run_hash(cfg, name)
    done = folder / "selection.json"
    if done.exists():
        old = json.loads(done.read_text())
        if (old["run_hash"], old["data_sha256"], old["environment"]["code_sha256"]) != (h, data_sha, protocol.code_hash()):
            raise RuntimeError(f"{folder} was made with another configuration, code or data file; use a new output folder")
        return "skipped"
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    t0, spec, ev, base = time.time(), cfg["models"][name], cfg["evaluation"], seed * 100 + fold
    shared = {}
    if spec.get("graph") == "shared":
        g = json.loads((run_dir(out, GRAPH_MODEL, seed, fold) / "selection.json").read_text())
        shared = {k: g["chosen"][k] for k in ("metric", "k")}
    inner = list(StratifiedKFold(ev["inner_folds"], shuffle=True, random_state=base).split(X_train, y_train))
    tried, history, best = [], [], None
    for c, grid_hp in enumerate(candidates(spec)):
        hp = {**grid_hp, **shared}
        oof, aucs, epochs = np.full(len(y_train), np.nan), [], []
        for i, (tr, va) in enumerate(inner):
            s = base * 10 + i
            Z, y, S, metric, [(Zv, Sv)], _ = prepare(cfg, name, hp, X_train.iloc[tr], y_train[tr], [X_train.iloc[va]], s)
            m = make_model(cfg, name, hp, s)
            m.metric = metric
            m.fit(Z, y, S, validation=(Zv, Sv, y_train[va]))
            oof[va] = m.score(Zv, Sv)[0]
            aucs.append(roc_auc_score(y_train[va], oof[va]))
            epochs.append(m.epochs)
            history += [(c, i, *row) for row in m.history]
        if not np.isfinite(oof).all():
            raise RuntimeError("missing or non-finite inner predictions")
        tried.append({**hp, "inner_auroc": float(np.mean(aucs)), "inner_auroc_by_fold": [float(a) for a in aucs],
                      "epochs_by_fold": epochs})
        if best is None or np.mean(aucs) > best[0]:
            best = (np.mean(aucs), hp, oof, epochs)
    _, hp, oof, epochs = best
    a, b = fit_calibration(y_train, oof)
    p = 1 / (1 + np.exp(-(a * oof + b)))
    pd.DataFrame({"row_id": X_train.index, "y_true": y_train, "score": oof, "prob": p}).to_csv(
        folder / "inner_predictions.csv", index=False)
    if history:
        pd.DataFrame(history, columns=["candidate", "inner_fold", "epoch", "train_loss", "val_loss"]).to_csv(
            folder / "inner_history.csv", index=False)
    write_json(done, {
        "model": name, "seed": seed, "fold": fold, "run_hash": h, "data_sha256": data_sha, "chosen": hp,
        "epochs": None if epochs[0] is None else int(np.median(epochs)), "calibration": {"slope": a, "intercept": b},
        "thresholds": choose_thresholds(y_train, p, ev), "candidates": tried, "n_training_patients": len(y_train),
        "n_fits": len(tried) * len(inner), "seconds": round(time.time() - t0, 2), "environment": environment()})
    return "ran"


def freeze_selections(out, jobs):
    """Hash every selection. Fails if any is missing, so no fold is tested while tuning is still open."""
    out, path = Path(out), Path(out) / "selections.json"
    now = {}
    for name, seed, fold in jobs:
        f = run_dir(out, name, seed, fold) / "selection.json"
        if not f.exists():
            raise PermissionError(f"model selection is unfinished: {f}")
        now[f"{name}/seed{seed}_fold{fold}"] = hashlib.sha256(f.read_bytes()).hexdigest()
    if path.exists():
        if json.loads(path.read_text()) != now:
            raise PermissionError("selections changed after they were frozen")
    else:
        write_json(path, now)
    return now


# ---------------------------------------------------------------- step 2: the outer test fold

def run_test(cfg, name, seed, fold, X, y, info, out, lock):
    frozen = protocol.require_frozen(cfg, lock)
    folder, key = run_dir(out, name, seed, fold), f"{name}/seed{seed}_fold{fold}"
    manifest = Path(out) / "selections.json"
    if not manifest.exists():
        raise PermissionError("selections are not frozen")
    raw = (folder / "selection.json").read_bytes()
    if json.loads(manifest.read_text()).get(key) != hashlib.sha256(raw).hexdigest():
        raise PermissionError(f"{key}: selection differs from the frozen one")
    sel = json.loads(raw)
    if (sel["run_hash"], sel["data_sha256"]) != (run_hash(cfg, name), info["sha256"]):
        raise PermissionError(f"{key}: selection belongs to another configuration or data file")
    if (folder / "run.json").exists():
        return "skipped"
    torch.set_num_threads(1)
    ev, hp, s = cfg["evaluation"], sel["chosen"], (seed * 100 + fold) * 10 + 9
    train, test = data.outer_split(y, seed, fold, ev["outer_folds"])
    t0 = time.time()
    Z, yt, S, metric, _, prep = prepare(cfg, name, hp, X.iloc[train], y[train], [], s)
    m = make_model(cfg, name, hp, s)
    m.metric = metric
    m.fit(Z, yt, S, epochs=sel["epochs"] or 1)
    fit_seconds = time.time() - t0
    a, b = sel["calibration"]["slope"], sel["calibration"]["intercept"]

    def predict(A):
        score, w = m.score(prep.transform(A), prep.similarity_space(A, hp.get("metric", "euclidean"))[0] if S is not None else None)
        return score, 1 / (1 + np.exp(-(a * score + b))), w

    X_test = X.iloc[test]
    t1 = time.time()
    score, prob, w = predict(X_test)
    predict_seconds = time.time() - t1
    if not np.isfinite(prob).all():
        raise RuntimeError("non-finite predictions")
    pred = pd.DataFrame({"row_id": test, "y_true": y[test], "score": score, "prob": prob,
                         "complete_record": X_test.notna().all(axis=1).to_numpy().astype(int)})
    if "status" in info:
        pred["status"] = info["status"][test]
    for t, v in sel["thresholds"].items():
        pred[f"flag_{t}"] = (prob >= v).astype(int)
    if w is not None:
        pred["w_graph"], pred["w_features"] = w[:, 0], w[:, 1]
    pred.to_csv(folder / "predictions.csv", index=False)
    if len(info.get("unknown_outcome", ())):          # never trained on; scored for the sensitivity analyses only
        u = predict(info["unknown_outcome"])
        pd.DataFrame({"unknown_id": range(len(u[0])), "score": u[0], "prob": u[1]}).to_csv(folder / "unknown_outcome.csv", index=False)
    if name in cfg["robustness"]["models"]:
        pd.DataFrame({"row_id": test, "y_true": y[test], **{
            k: predict(P)[0] for k, P in data.perturbations(X_test, prep.sd_, cfg, seed * 100 + fold).items()
        }}).to_csv(folder / "robustness.csv", index=False)
    np.savez(folder / "split.npz", train=train, test=test)
    joblib.dump(prep, folder / "preprocessing.joblib")
    m.save(folder)
    if m.history:
        pd.DataFrame(m.history, columns=["epoch", "train_loss", "val_loss"]).drop(columns="val_loss").to_csv(
            folder / "refit_history.csv", index=False)
    write_json(folder / "run.json", {
        "model": name, "seed": seed, "fold": fold, "selection_sha256": hashlib.sha256(raw).hexdigest(),
        "data_sha256": info["sha256"], "data_verified": info["verified_against_expected"], "protocol": frozen,
        "chosen": hp, "epochs": sel["epochs"], "n_parameters": m.n_parameters, "fit_seconds": round(fit_seconds, 3),
        "predict_ms_per_patient": round(1000 * predict_seconds / len(test), 4),
        "selection_seconds": sel["seconds"], "environment": environment()})
    return "ran"
