"""Gate 2 checks, on artificial data only. No result here describes real patients."""
import copy
import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd import protocol  # noqa: E402
from cvd.data import framingham as data  # noqa: E402
from cvd.data import outcome as oc  # noqa: E402
from cvd.evaluation import framingham as ev  # noqa: E402
from cvd.graphs.knn import build_neighbours  # noqa: E402
from cvd.models.framingham import GATLayer, RiskNet  # noqa: E402
from cvd.training import framingham as tr  # noqa: E402

torch.set_num_threads(1)
CFG = yaml.safe_load(open(ROOT / "configs/framingham_corrected.yaml"))
FAST = copy.deepcopy(CFG)
FAST["dataset"]["expected"] = None
FAST["network"].update(max_epochs=40, patience=8)
FAST["evaluation"].update(seeds=[101], inner_folds=3, bootstrap=100)
for _s in FAST["models"].values():
    _s["grid"] = {k: v[:1] for k, v in _s["grid"].items()}
FAST["models"]["gat"]["grid"]["metric"] = ["gower", "euclidean"]
DS, NET = FAST["dataset"], FAST["network"]
NETWORKS = [n for n, s in CFG["models"].items() if s["kind"] == "network"]
GRAPHS = [n for n in NETWORKS if CFG["models"][n].get("graph")]


def artificial(n=600, seed=0, signal=1.0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({c: r.normal(50, 10, n) for c in DS["continuous"]})
    d["education"] = r.integers(1, 5, n)
    for c in DS["binary"]:
        d[c] = r.integers(0, 2, n)
    d["cigsPerDay"] = np.where(d.currentSmoker == 1, r.integers(1, 40, n), 0)
    p = 1 / (1 + np.exp(1.7 - signal * (d.age - 50) / 10))
    y = (r.random(n) < p).astype(int)
    d.loc[r.choice(n, n // 10, False), "glucose"] = np.nan
    return add_labels(d, y, r)


def add_labels(d, y, r):
    """Outcome, its reason, and the original label with its known fault, as in the real file."""
    status = np.where(y == 1, oc.CHD, r.choice([oc.NONE, oc.LATER, oc.DIED, oc.ENDED], len(d), p=[.7, .2, .07, .03]))
    return d.assign(TenYearCHD=np.isin(status, (oc.CHD, *oc.FALSE_POSITIVE)).astype(int), CHD10_corrected=y, CHD10_status=status)


def cohort(tmp, **kw):
    artificial(**kw).to_csv(tmp / "d.csv", index=False)
    return data.load(tmp / "d.csv", DS)


def do_select(cfg, name, X, y, info, out, seed=101, fold=0):
    train, _ = data.outer_split(y, seed, fold, 5)
    if cfg["models"][name].get("graph") == "shared":
        tr.select(cfg, "gat", seed, fold, X.iloc[train], y[train], info["sha256"], out)
    return tr.select(cfg, name, seed, fold, X.iloc[train], y[train], info["sha256"], out)


def lock_for(cfg, tmp):
    p = tmp / "lock.json"
    if not p.exists():
        protocol.freeze(cfg, "automated test", p)
    return p


def read(out, name, file="selection.json", seed=101, fold=0):
    p = tr.run_dir(out, name, seed, fold) / file
    return json.loads(p.read_text()) if file.endswith("json") else pd.read_csv(p)


# ------------------------------------------------------------ data and preprocessing

def test_wrong_file_or_missing_labels_stop_the_run(tmp_path):
    d, f = artificial(), tmp_path / "d.csv"
    d.to_csv(f, index=False)
    with pytest.raises(ValueError, match="not the expected"):
        data.load(f, CFG["dataset"])
    d.drop(columns="CHD10_corrected").to_csv(f, index=False)
    with pytest.raises(ValueError, match="unexpected columns"):
        data.load(f, DS)
    d.assign(CHD10_corrected=np.nan).to_csv(f, index=False)
    with pytest.raises(ValueError):
        data.load(f, DS)


def test_each_patient_is_tested_once_per_repeat(tmp_path):
    _, y, _ = cohort(tmp_path)
    tested = []
    for fold in range(5):
        a, b = data.outer_split(y, 101, fold, 5)
        assert not set(a) & set(b) and abs(y[a].mean() - y[b].mean()) < 0.02
        tested += list(b)
    assert sorted(tested) == list(range(len(y)))


@pytest.mark.parametrize("imputation", ["simple", "iterative"])
def test_preprocessing_is_learned_from_training_rows_only(tmp_path, imputation):
    X, _, _ = cohort(tmp_path)
    p = data.Preprocessor(DS, imputation).fit(X.iloc[:400])
    before = {k: copy.deepcopy(v) for k, v in vars(p).items() if k.endswith("_") and k != "iterative_"}
    held = X.iloc[400:]
    together, alone = p.transform(held), np.vstack([p.transform(held.iloc[[i]]) for i in range(5)])
    assert np.allclose(together[:5], alone) and np.isfinite(together).all()
    p.similarity_space(held * 100, "gower")
    assert all(before[k].equals(getattr(p, k)) for k in before)
    assert np.allclose(p.transform(X.iloc[:400]).mean(0), 0, atol=1e-9)


def test_missing_cigarettes_use_smokers_only(tmp_path):
    X, _, _ = cohort(tmp_path)
    smokers = X.index[X.currentSmoker == 1]
    X.loc[smokers[:5], "cigsPerDay"] = np.nan
    p = data.Preprocessor(DS).fit(X)
    assert (p.impute(X).loc[smokers[:5], "cigsPerDay"] == X.loc[smokers, "cigsPerDay"].median()).all()


def test_smote_keeps_real_rows_and_valid_categories(tmp_path):
    X, y, _ = cohort(tmp_path)
    Z = data.Preprocessor(DS).fit(X).transform(X)
    A, b = data.smote_training_rows(Z, y, DS, 0)
    assert (b == 0).sum() == (b == 1).sum() and np.allclose(A[:len(Z)], Z)
    for j in range(len(DS["continuous"]), Z.shape[1]):
        assert set(np.unique(A[:, j])) <= set(np.unique(Z[:, j]))


# ------------------------------------------------------------ graph

def test_mixed_distance_matches_its_definition(tmp_path):
    X, _, _ = cohort(tmp_path)
    p = data.Preprocessor(DS).fit(X)
    S, metric = p.similarity_space(X, "gower")
    F, total = p.impute(X).iloc[:2], 0
    for c in DS["continuous"]:
        v = ((F[c] - p.q05_[c]) / (p.q95_[c] - p.q05_[c])).clip(0, 1)
        total += abs(v.iloc[0] - v.iloc[1])
    total += abs(F.education.iloc[0] - F.education.iloc[1]) / 3 + sum(F[c].iloc[0] != F[c].iloc[1] for c in DS["binary"])
    assert metric == "manhattan" and np.isclose(np.abs(S[0] - S[1]).sum(), total / 15)


@pytest.mark.parametrize("mode", ["knn", "random"])
def test_neighbours_are_training_patients_even_with_duplicates(mode):
    r = np.random.default_rng(0)
    A = np.repeat(r.normal(size=(20, 3)), 4, axis=0)
    t = build_neighbours(A, r.normal(size=(15, 3)), 5, mode=mode)
    assert t.shape == (95, 6) and (t[:, 0] == np.arange(95)).all() and t[:, 1:].max() < 80
    assert all(i not in row[1:] and len(set(row)) == 6 for i, row in enumerate(t))


def test_graph_layer_matches_a_direct_calculation():
    r = np.random.default_rng(0)
    x, nbr = torch.tensor(r.normal(size=(30, 6)), dtype=torch.float), torch.tensor(r.integers(0, 30, (30, 5)))
    layer = GATLayer(6, 8, 4, 0.0)
    out, att = layer(x, nbr)
    Wh = layer.W(x).view(30, 4, 8)
    direct = torch.stack([sum(att[i, j, :, None] * Wh[nbr[i, j]] for j in range(5)) for i in range(30)])
    assert torch.allclose(out, direct, atol=1e-6) and torch.allclose(att.sum(1), torch.ones(30, 4))


def test_graph_construction_cannot_receive_labels():
    assert set(inspect.signature(build_neighbours).parameters) == {"S_train", "S_held", "k", "metric", "mode", "seed"}
    assert list(inspect.signature(data.Preprocessor.fit).parameters) == ["self", "X"]


# ------------------------------------------------------------ networks

def network(name, n=100, hp=None, seed=0):
    r = np.random.default_rng(seed)
    Z = r.normal(size=(n, 15))
    m = tr.NetworkModel(CFG["models"][name], {"k": 5, "metric": "euclidean", "dropout": 0.0, "weight_decay": 0, **(hp or {})},
                        CFG["network"], seed, "euclidean")
    return m, Z, r


@pytest.mark.parametrize("name", NETWORKS)
def test_forward_pass_and_gradients(name):
    m, Z, _ = network(name)
    m.build(Z, Z)
    x, nbr, _ = m._inputs()
    s, _ = m.model(x, nbr)
    assert s.shape == (100,) and torch.isfinite(s).all()
    torch.nn.functional.binary_cross_entropy_with_logits(s, (x[:, 0] > 0).float()).backward()
    for k, p in m.model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), k
        # Structurally unused weights: attention over a single item, and recurrence over a single step.
        unused = (name == "scalar_gate_none" and ".a_" in k) or (
            name == "bilstm_t1" and ("weight_hh" in k or "features.att" in k))
        assert (p.grad.abs().sum() == 0) if unused else (p.grad.abs().sum() > 0), k


@pytest.mark.parametrize("name", NETWORKS)
def test_network_can_overfit_a_small_sample(name):
    m, Z, r = network(name, 60)
    y = r.integers(0, 2, 60)
    m.net = {**CFG["network"], "lr": 0.01}
    m.fit(Z, y, Z, epochs=400)
    m.model.eval()
    x, nbr, _ = m._inputs()
    assert roc_auc_score(y, m.model(x, nbr)[0].detach()) > 0.95


@pytest.mark.parametrize("name", GRAPHS)
def test_held_out_patients_do_not_affect_anyone_else(name):
    m, Z, r = network(name)
    m.build(Z, Z)
    B = r.normal(size=(30, 15))
    assert np.allclose(m.score(B, B)[0], np.concatenate([m.score(B[[i]], B[[i]])[0] for i in range(30)]), atol=1e-5)
    m.model.eval()
    x, nbr, start = m._inputs(B, B)
    x0, nbr0, _ = m._inputs()
    with torch.no_grad():
        assert torch.allclose(m.model(x, nbr)[0][:start], m.model(x0, nbr0)[0], atol=1e-5)


@pytest.mark.parametrize("name", GRAPHS)
def test_neighbour_information_reaches_the_prediction(name):
    """Change ONLY the neighbours' values, keeping the patient fixed."""
    m, Z, r = network(name)
    m.build(Z, Z)
    m.model.eval()
    x, nbr, _ = m._inputs()
    i, x2 = 0, x.clone()
    x2[nbr[i, 1:]] += 2.0
    with torch.no_grad():
        change = abs(float(m.model(x2, nbr)[0][i] - m.model(x, nbr)[0][i]))
    assert change < 1e-6 if name == "scalar_gate_none" else change > 1e-3


def planted(name, seed=0, n=1200, k=5):
    """The outcome depends only on the neighbours' first predictor. Returns AUROC on new patients."""
    r = np.random.default_rng(seed)
    Z = r.normal(size=(n + 400, 15))
    nbr = np.column_stack([np.arange(n + 400), [r.choice(n, k + 1, False)[:k] for _ in range(n + 400)]])
    y = (Z[nbr[:, 1:], 0].mean(1) > 0).astype(int)
    if name == "scalar_gate_none":
        nbr = nbr[:, :1]
    s = CFG["models"][name]
    torch.manual_seed(seed)
    model = RiskNet(15, CFG["network"], 0.0, s.get("encoder"), bool(s.get("graph")), s.get("fusion"))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    x, t = torch.tensor(Z, dtype=torch.float), torch.tensor(y, dtype=torch.float)
    g = torch.tensor(nbr) if s.get("graph") else None
    for _ in range(120):
        opt.zero_grad()
        out = model(x[:n], None if g is None else g[:n])[0]
        torch.nn.functional.binary_cross_entropy_with_logits(out, t[:n]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return roc_auc_score(y[n:], model(x, g)[0][n:])


@pytest.mark.parametrize("name", ["gat", "fusion_fixed", "fusion_global", "fusion_concat", "scalar_gate", "feature_gate"])
def test_planted_graph_signal_is_recovered(name):
    assert planted(name) > 0.8


@pytest.mark.parametrize("name", ["mlp", "scalar_gate_none"])
def test_planted_graph_signal_is_invisible_without_a_graph(name):
    assert abs(planted(name) - 0.5) < 0.1


def test_fusion_rules_share_starting_weights_and_can_learn():
    fixed, Z, _ = network("fusion_fixed")
    fixed.build(Z, Z)
    for name in ("fusion_global", "fusion_concat", "scalar_gate", "feature_gate"):
        m, _, _ = network(name)
        m.build(Z, Z)
        a, b = fixed.model.state_dict(), m.model.state_dict()
        assert all(torch.equal(a[k], b[k]) for k in a), name
        start = [p.clone() for p in m.model.fusion.parameters()]
        m.fit(Z, (Z[:, 0] > 0).astype(int), Z, epochs=20)
        assert all(not torch.equal(p, q) for p, q in zip(start, m.model.fusion.parameters())), name
    w = m.score(Z, Z)[1]
    assert np.allclose(w.sum(1), 1, atol=1e-6) and w.min() >= 0


# ------------------------------------------------------------ leakage in the full procedure

@pytest.mark.parametrize("name", ["logreg_smote", "grad_boosting", "scalar_gate", "scalar_gate_iterative"])
def test_outer_test_patients_cannot_influence_selection(tmp_path, name):
    """Corrupt the test patients' features and labels: nothing chosen or fitted may move."""
    X, y, info = cohort(tmp_path)
    train, test = data.outer_split(y, 101, 0, 5)
    X2, y2 = X.copy(), y.copy()
    X2.iloc[test] = X2.iloc[test] * 50 + 7
    y2[test] = 1 - y2[test]
    for d, A, b in (("a", X, y), ("b", X2, y2)):
        for m in ([] if name in ("logreg_smote", "grad_boosting") else ["gat"]) + [name]:
            tr.select(FAST, m, 101, 0, A.iloc[train], b[train], info["sha256"], tmp_path / d)
    a, b = (read(tmp_path / d, name) for d in "ab")
    for key in ("chosen", "epochs", "calibration", "thresholds", "candidates"):
        assert a[key] == b[key], key


def test_inner_validation_rows_never_reach_fitting(tmp_path, monkeypatch):
    """Record every row used to fit preprocessing, build graphs and train, and compare with the scored rows."""
    X, y, info = cohort(tmp_path)
    train, test = data.outer_split(y, 101, 0, 5)
    fitted, real = [], tr.prepare

    def spy(cfg, name, hp, X_fit, y_fit, held, seed):
        fitted.append((set(X_fit.index), set(held[0].index)))
        return real(cfg, name, hp, X_fit, y_fit, held, seed)

    monkeypatch.setattr(tr, "prepare", spy)
    do_select(FAST, "scalar_gate", X, y, info, tmp_path)
    assert len(fitted) == 9  # (2 graph candidates + 1 fusion candidate) x 3 inner folds
    for fit, held in fitted:
        assert not fit & held and not (fit | held) & set(test) and fit | held == set(train)


@pytest.mark.parametrize("name", ["logreg_smote", "scalar_gate"])
def test_preprocessing_smote_and_graph_receive_fitting_rows_only(tmp_path, monkeypatch, name):
    """Watch the learning steps themselves: scaler and imputer, SMOTE, and the graph's senders."""
    X, y, info = cohort(tmp_path)
    train, test = data.outer_split(y, 101, 0, 5)
    fits, rows, fit, smote, graph = [], [], data.Preprocessor.fit, data.smote_training_rows, tr.build_neighbours
    monkeypatch.setattr(data.Preprocessor, "fit", lambda self, A: fits.append(set(A.index)) or fit(self, A))
    monkeypatch.setattr(data, "smote_training_rows", lambda Z, *a: rows.append((len(fits), len(Z))) or smote(Z, *a))
    monkeypatch.setattr(tr, "build_neighbours", lambda S, *a: rows.append((len(fits), len(S))) or graph(S, *a))
    do_select(FAST, name, X, y, info, tmp_path)
    tr.freeze_selections(tmp_path, [(name, 101, 0)])
    tr.run_test(FAST, name, 101, 0, X, y, info, tmp_path, lock_for(FAST, tmp_path))
    inner = list(StratifiedKFold(3, shuffle=True, random_state=10100).split(train, y[train]))
    allowed = [set(train[a]) for a, _ in inner]
    assert all(f in allowed for f in fits[:-1]) and fits[-1] == set(train)
    assert rows and all(n == len(fits[i - 1]) for i, n in rows)


def test_final_refit_uses_outer_training_rows_only(tmp_path, monkeypatch):
    X, y, info = cohort(tmp_path)
    train, _ = data.outer_split(y, 101, 0, 5)
    do_select(FAST, "logreg", X, y, info, tmp_path)
    tr.freeze_selections(tmp_path, [("logreg", 101, 0)])
    seen, real = [], tr.prepare
    monkeypatch.setattr(tr, "prepare", lambda c, n, h, X_fit, *a: seen.append(set(X_fit.index)) or real(c, n, h, X_fit, *a))
    tr.run_test(FAST, "logreg", 101, 0, X, y, info, tmp_path, lock_for(FAST, tmp_path))
    assert seen == [set(train)]


def test_thresholds_and_calibration_are_taken_from_the_frozen_selection(tmp_path):
    X, y, info = cohort(tmp_path)
    do_select(FAST, "logreg", X, y, info, tmp_path)
    tr.freeze_selections(tmp_path, [("logreg", 101, 0)])
    tr.run_test(FAST, "logreg", 101, 0, X, y, info, tmp_path, lock_for(FAST, tmp_path))
    s, p, inner = read(tmp_path, "logreg"), read(tmp_path, "logreg", "predictions.csv"), read(tmp_path, "logreg", "inner_predictions.csv")
    c = s["calibration"]
    assert np.allclose(p.prob, 1 / (1 + np.exp(-(c["slope"] * p.score + c["intercept"]))))
    for t, v in s["thresholds"].items():
        assert (p[f"flag_{t}"] == (p.prob >= v)).all()
    pos, neg = inner[inner.y_true == 1].prob, inner[inner.y_true == 0].prob
    assert (neg < s["thresholds"]["specificity_target"]).mean() >= 0.8
    assert (pos >= s["thresholds"]["sensitivity_target"]).mean() >= 0.8


def test_test_folds_are_locked(tmp_path):
    X, y, info = cohort(tmp_path)
    args = (FAST, "logreg", 101, 0, X, y, info, tmp_path)
    do_select(FAST, "logreg", X, y, info, tmp_path)
    with pytest.raises(PermissionError, match="not frozen"):
        tr.run_test(*args, None)
    lock = lock_for(FAST, tmp_path)
    with pytest.raises(PermissionError, match="selections are not frozen"):
        tr.run_test(*args, lock)
    with pytest.raises(PermissionError, match="unfinished"):
        tr.freeze_selections(tmp_path, [("logreg", 101, 0), ("mlp", 101, 0)])
    tr.freeze_selections(tmp_path, [("logreg", 101, 0)])
    changed = copy.deepcopy(FAST)
    changed["network"]["hidden"] = 64
    with pytest.raises(PermissionError, match="config_sha256"):
        tr.run_test(changed, *args[1:], lock)
    f = tr.run_dir(tmp_path, "logreg", 101, 0) / "selection.json"
    f.write_text(f.read_text().replace('"youden": 0', '"youden": 1'))
    with pytest.raises(PermissionError, match="differs from the frozen"):
        tr.run_test(*args, lock)
    assert not (f.parent / "predictions.csv").exists()
    with pytest.raises(FileExistsError):
        protocol.freeze(FAST, "someone", lock)


@pytest.mark.parametrize("name", ["logreg_smote", "scalar_gate"])
def test_random_labels_score_at_chance(tmp_path, name):
    X, y, info = cohort(tmp_path, n=1500, signal=0.0)
    lock, jobs = lock_for(FAST, tmp_path), [(name, 101, f) for f in range(5)]
    for j in jobs:
        do_select(FAST, name, X, y, info, tmp_path, fold=j[2])
    tr.freeze_selections(tmp_path, jobs)
    aucs = []
    for j in jobs:
        tr.run_test(FAST, *j, X, y, info, tmp_path, lock)
        d = read(tmp_path, name, "predictions.csv", fold=j[2])
        aucs.append(roc_auc_score(d.y_true, d.score))
    assert abs(np.mean(aucs) - 0.5) < 0.07, aucs


# ------------------------------------------------------------ reproducibility

@pytest.mark.parametrize("name", ["random_forest", "scalar_gate", "bilstm_t5"])
def test_same_seed_gives_identical_files_and_checkpoints_reload(tmp_path, name):
    X, y, info = cohort(tmp_path)
    lock = lock_for(FAST, tmp_path)
    for d in "ab":
        do_select(FAST, name, X, y, info, tmp_path / d)
        tr.freeze_selections(tmp_path / d, [(name, 101, 0)])
        tr.run_test(FAST, name, 101, 0, X, y, info, tmp_path / d, lock)
    for f in ("inner_predictions.csv", "predictions.csv"):
        a, b = (tr.run_dir(tmp_path / d, name, 101, 0) / f for d in "ab")
        assert a.read_bytes() == b.read_bytes(), f
    if name == "scalar_gate":
        import joblib
        folder = tr.run_dir(tmp_path / "a", name, 101, 0)
        prep, ck = joblib.load(folder / "preprocessing.joblib"), torch.load(folder / "checkpoint.pt")
        train, test = data.outer_split(y, 101, 0, 5)
        S = lambda A: prep.similarity_space(A, ck["hp"]["metric"])[0]
        m = tr.NetworkModel(FAST["models"][name], ck["hp"], NET, 0, ck["metric"]).build(prep.transform(X.iloc[train]), S(X.iloc[train]))
        m.model.load_state_dict(ck["state"])
        again = m.score(prep.transform(X.iloc[test]), S(X.iloc[test]))[0]
        assert np.allclose(again, read(tmp_path / "a", name, "predictions.csv").score, atol=1e-6)


def test_resume_is_guarded(tmp_path):
    X, y, info = cohort(tmp_path)
    assert do_select(FAST, "logreg", X, y, info, tmp_path) == "ran"
    assert do_select(FAST, "logreg", X, y, info, tmp_path) == "skipped"
    other = copy.deepcopy(FAST)
    other["models"]["logreg"]["grid"]["C"] = [5.0]
    with pytest.raises(RuntimeError, match="another configuration"):
        do_select(other, "logreg", X, y, info, tmp_path)


# ------------------------------------------------------------ statistics

def fake_predictions(n=300, seeds=(1, 2)):
    r = np.random.default_rng(0)
    y, runs = r.integers(0, 2, n), {}
    for s in seeds:
        perm = r.permutation(n)
        for f in range(5):
            i = np.sort(perm[f::5])
            score = (r.normal(size=len(i)) + y[i]).round(1)
            d = pd.DataFrame({"row_id": i, "y_true": y[i], "score": score, "prob": 1 / (1 + np.exp(-score))})
            for t in ev.POINTS:
                d[f"flag_{t}"] = (d.prob > 0.6).astype(int)
            runs[s, f] = d
    return runs, n


def test_weighted_metrics_match_scikit_learn():
    runs, n = fake_predictions()
    d, W = pd.concat([runs[1, f] for f in range(5)]), np.random.default_rng(1).multinomial(300, np.full(300, 1 / 300), size=4).astype(float)
    y, s, w = d.y_true.to_numpy(), d.score.to_numpy(), W[:, d.row_id]
    assert np.allclose(ev.w_auroc(y, s, w), [roc_auc_score(y, s, sample_weight=v) for v in w])
    assert np.allclose(ev.w_auprc(y, s, w), [average_precision_score(y, s, sample_weight=v) for v in w])


@pytest.mark.parametrize("distinct_scores", [2, 5, 40, None])
def test_bootstrap_weights_equal_literal_resampling(distinct_scores):
    """Weights must give what scikit-learn gives when patients are physically duplicated, ties included."""
    r = np.random.default_rng(3)
    y, s = r.integers(0, 2, 400), r.normal(size=400)
    if distinct_scores:
        s = np.floor(distinct_scores * r.random(400)) + 0.0
    counts = r.multinomial(400, np.full(400, 1 / 400), size=20)
    W = counts.astype(float)
    copies = [np.repeat(np.arange(400), c) for c in counts]
    assert np.allclose(ev.w_auroc(y, s, W), [roc_auc_score(y[i], s[i]) for i in copies], atol=1e-10)
    assert np.allclose(ev.w_auprc(y, s, W), [average_precision_score(y[i], s[i]) for i in copies], atol=1e-10)
    assert np.isclose(ev.w_auprc(y, s, np.ones((1, 400)))[0], average_precision_score(y, s), atol=1e-12)


def test_calibration_matches_statsmodels_and_scikit_learn():
    sm = pytest.importorskip("statsmodels.api")
    from sklearn.calibration import calibration_curve
    r = np.random.default_rng(4)
    x = r.normal(-1.7, 1, 2000)
    y, p = (r.random(2000) < 1 / (1 + np.exp(-(0.4 + 0.7 * x)))).astype(int), 1 / (1 + np.exp(-x))
    W = np.vstack([np.ones(2000), r.multinomial(2000, np.full(2000, 1 / 2000), size=3)]).astype(float)
    a, b = ev.w_calibration(y, p, W)
    for i, w in enumerate(W):
        k = np.repeat(np.arange(2000), w.astype(int))
        slope = sm.GLM(y[k], sm.add_constant(x[k]), family=sm.families.Binomial()).fit(tol=1e-12).params[1]
        inter = sm.GLM(y[k], np.ones((2000, 1)), family=sm.families.Binomial(), offset=x[k]).fit(tol=1e-12).params[0]
        assert np.isclose(b[i], slope, atol=1e-7) and np.isclose(a[i], inter, atol=1e-7)
    seen, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
    assert np.allclose(ev.calibration_points(y, p), np.column_stack([predicted, seen]), atol=1e-12)


def test_calibration_metrics_recover_known_distortion():
    """Perfect risks give intercept 0 and slope 1; overconfident risks give slope 0.5; doubled odds give -log 2."""
    r = np.random.default_rng(5)
    x = r.normal(-1.7, 1, 400000)
    y, one = (r.random(len(x)) < 1 / (1 + np.exp(-x))).astype(int), np.ones((1, len(x)))
    P = lambda z: 1 / (1 + np.exp(-z))
    assert np.allclose(np.ravel(ev.w_calibration(y, P(x), one)), [0, 1], atol=0.02)
    assert np.isclose(ev.w_calibration(y, P(2 * x), one)[1][0], 0.5, atol=0.01)
    assert np.isclose(ev.w_calibration(y, P(x + np.log(2)), one)[0][0], -np.log(2), atol=0.02)


def test_brier_and_threshold_metrics_match_scikit_learn():
    from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score
    runs, n = fake_predictions()
    e = ev.estimates(runs, np.ones((1, n)))
    per = [pd.concat([runs[s, f] for f in range(5)]) for s in (1, 2)]
    flag = "flag_youden"
    for key, fn in {"brier": lambda d: brier_score_loss(d.y_true, d.prob), "youden.sensitivity": lambda d: recall_score(d.y_true, d[flag]),
                    "youden.specificity": lambda d: recall_score(d.y_true, d[flag], pos_label=0), "youden.ppv": lambda d: precision_score(d.y_true, d[flag]),
                    "youden.npv": lambda d: precision_score(d.y_true, d[flag], pos_label=0), "youden.f1": lambda d: f1_score(d.y_true, d[flag])}.items():
        assert np.isclose(e[key][0], np.mean([fn(d) for d in per]), atol=1e-12), key


def test_platt_parameters_come_from_inner_predictions_only(tmp_path):
    """Refit the calibration from the saved inner predictions with statsmodels; no test row may be among them."""
    sm = pytest.importorskip("statsmodels.api")
    X, y, info = cohort(tmp_path)
    do_select(FAST, "mlp", X, y, info, tmp_path)
    d, c = read(tmp_path, "mlp", "inner_predictions.csv"), read(tmp_path, "mlp")["calibration"]
    fit = sm.GLM(d.y_true, sm.add_constant(d.score), family=sm.families.Binomial()).fit(tol=1e-12).params.to_numpy()
    assert np.allclose(fit, [c["intercept"], c["slope"]], atol=2e-3)
    train, test = data.outer_split(y, 101, 0, 5)
    assert set(d.row_id) == set(train) and not set(d.row_id) & set(test)


def comparison_inputs():
    """Two correlated artificial models, five repeats of five folds."""
    runs, n = fake_predictions(seeds=(1, 2, 3, 4, 5))
    r = np.random.default_rng(9)
    other = {k: d.assign(score=d.score + r.normal(0, 0.6, len(d))) for k, d in runs.items()}
    return {"a": runs, "b": other}, n


def test_paired_bootstrap_matches_an_explicit_loop():
    """Resample patients by hand; each carries every prediction from both models."""
    preds, n = comparison_inputs()
    boot = ev.bootstrap(preds, n, 15, seed=0)
    counts = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=15)
    for i in range(15):
        diffs = []
        for k in preds["a"]:
            a, b = preds["a"][k].set_index("row_id"), preds["b"][k].set_index("row_id")
            ids = np.repeat(a.index, counts[i][a.index])
            diffs.append(roc_auc_score(a.y_true[ids], a.score[ids]) - roc_auc_score(b.y_true[ids], b.score[ids]))
        assert np.isclose(np.mean(diffs), boot["a"]["auroc"][i] - boot["b"]["auroc"][i], atol=1e-10)


def test_point_estimate_bootstrap_and_comparison_share_one_estimand():
    preds, n = comparison_inputs()
    est = {m: ev.estimates(r, np.ones((1, n)))["auroc"][0] for m, r in preds.items()}
    by_hand = {m: np.mean([roc_auc_score(d.y_true, d.score) for d in r.values()]) for m, r in preds.items()}
    auc = pd.DataFrame({m: {k: roc_auc_score(d.y_true, d.score) for k, d in r.items()} for m, r in preds.items()})
    cfg = {"primary_comparison": ["a", "b"], "secondary_comparisons": [["b", "a"]], "exploratory_comparisons": [], "outer_folds": 5, "benchmark": 0.02}
    t = ev.compare(auc, ev.bootstrap(preds, n, 50), {m: ev.by_repeat(r, n) for m, r in preds.items()}, cfg)
    assert np.isclose(est["a"], by_hand["a"]) and np.isclose(t.difference[0], est["a"] - est["b"])
    assert np.isclose((t.bootstrap_low[0] + t.bootstrap_high[0]) / 2, t.difference[0])


def test_holm_matches_statsmodels():
    multi = pytest.importorskip("statsmodels.stats.multitest")
    for i in range(20):
        p = np.random.default_rng(i).random(3) ** 3
        assert np.allclose(ev.holm(p), multi.multipletests(p, method="holm")[1])


def test_repeating_predictions_does_not_shrink_the_bootstrap():
    """Five copies of one repeat hold no more information than one, so the interval must not narrow."""
    runs, n = fake_predictions(seeds=(1,))
    copies = {(s, f): d for s in range(5) for (_, f), d in runs.items()}
    a, b = (ev.bootstrap({"m": r}, n, 200)["m"]["auroc"] for r in (runs, copies))
    assert np.allclose(a, b)


def test_adjusted_interval_is_centred_and_adds_repeat_variance():
    runs, n = fake_predictions()
    boot, est, reps = ev.bootstrap({"m": runs}, n, 300)["m"], ev.estimates(runs, np.ones((1, n))), ev.by_repeat(runs, n)
    for k in ("auroc", "auprc", "brier", "youden.ppv"):
        e = float(est[k][0])
        assert np.isclose(e, reps[k].mean())
        lo, hi = ev.adjusted_interval(e, boot[k], reps[k])
        assert np.isclose((lo + hi) / 2, e)
        assert np.isclose((hi - lo) / 2, 1.959964 * np.sqrt(boot[k].var(ddof=1) + reps[k].var(ddof=1)), rtol=1e-6)


def test_corrected_interval_holm_and_wording():
    d = np.random.default_rng(0).normal(0.01, 0.01, 25)
    m, lo, hi, p = ev.corrected_interval(d, 5)
    from scipy import stats
    assert np.isclose(hi - m, stats.t.ppf(.975, 24) * np.sqrt((1 / 25 + 1 / 4) * d.var(ddof=1)))
    assert np.allclose(ev.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    text = [ev.interpret(*v, 0.02) for v in ((.021, .05), (.001, .03), (-.01, .01), (-.05, .01))]
    assert text[0].startswith("excludes 0, favours first; beyond") and "not excluded" in text[1]
    assert "within" in text[2] and text[3].startswith("includes 0")
    assert not any(w in t for t in text for w in ("clinical", "superior", "better"))


# ------------------------------------------------------------ whole pipeline from the command line

def cli(tmp, cfg, *args):
    (tmp / "c.yaml").write_text(yaml.safe_dump(cfg))
    return subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts/run_framingham.py"), *args, "--data", str(tmp / "d.csv"),
                           "--config", str(tmp / "c.yaml"), "--jobs", "2"], capture_output=True, text=True)


def test_pilot_produces_no_test_output(tmp_path):
    artificial().to_csv(tmp_path / "d.csv", index=False)
    r = cli(tmp_path, FAST, "pilot", "--out", str(tmp_path / "p"))
    assert r.returncode == 0, r.stderr
    names = {p.name for p in (tmp_path / "p").rglob("*") if p.is_file()}
    assert not names & {"predictions.csv", "run.json", "robustness.csv", "split.npz", "checkpoint.pt", "checkpoint.joblib"}
    y = artificial().CHD10_corrected.to_numpy()
    for f in FAST["pilot"]["folds"]:
        _, test = data.outer_split(y, 101, f, 5)
        for m in FAST["pilot"]["models"]:
            assert not set(read(tmp_path / "p", m, "inner_predictions.csv", fold=f).row_id) & set(test)


@pytest.mark.parametrize("name", list(CFG["models"]))
def test_every_model_completes_selection_and_testing(tmp_path, name):
    X, y, info = cohort(tmp_path)
    do_select(FAST, name, X, y, info, tmp_path)
    tr.freeze_selections(tmp_path, [(name, 101, 0)])
    assert tr.run_test(FAST, name, 101, 0, X, y, info, tmp_path, lock_for(FAST, tmp_path)) == "ran"
    p, run = read(tmp_path, name, "predictions.csv"), read(tmp_path, name, "run.json")
    _, test = data.outer_split(y, 101, 0, 5)
    assert np.array_equal(p.row_id, test) and p.prob.between(0, 1).all()
    assert run["protocol"]["approved_by"] and run["environment"]["cpu"] and run["environment"]["code_sha256"]


def test_final_pipeline_end_to_end(tmp_path):
    artificial().to_csv(tmp_path / "d.csv", index=False)
    cfg = copy.deepcopy(FAST)
    keep = ["logreg", "mlp", "gat", "fusion_fixed", "scalar_gate", "scalar_gate_random"]
    cfg["models"] = {k: v for k, v in cfg["models"].items() if k in keep}
    refused = cli(tmp_path, cfg, "final", "--out", str(tmp_path / "o"))
    assert refused.returncode != 0 and "not frozen" in refused.stderr
    lock = lock_for(cfg, tmp_path)
    r = cli(tmp_path, cfg, "final", "--out", str(tmp_path / "o"), "--lock", str(lock))
    assert r.returncode == 0, r.stderr
    assert "TEST DATA" in r.stdout and "test folds: 30 ran" in r.stdout
    m = pd.read_csv(tmp_path / "o/tables/metrics.csv").set_index(["model", "metric"]).estimate
    assert all(np.isclose(sum(m[n, f"youden.{k}"] for k in ("tp", "fp", "fn", "tn")), 600) for n in cfg["models"])
    c = pd.read_csv(tmp_path / "o/tables/comparisons.csv")
    assert (c.role == "primary").sum() == 1 and (c.role == "secondary").sum() == 3
    assert len(pd.read_csv(tmp_path / "o/tables/robustness.csv")) == 5 * 9
    boxes = {next(ln for ln in open(p, errors="ignore") if ln.startswith("%%BoundingBox")) for p in (tmp_path / "o/figures").glob("*.eps")}
    assert boxes == {"%%BoundingBox: 0 0 576 432\n"}
