"""Training, leakage, lock and sensitivity analyses for the manuscript network. Artificial data only."""
import copy
import itertools
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from test_framingham import ROOT, artificial, lock_for, read
from cvd.data import framingham as data
from cvd.data import outcome as oc
from cvd.evaluation import outcome_sensitivity as sens
from cvd.graphs.patients import patient_edges
from cvd.models.gat_bilstm import FraminghamNet
from cvd.training import framingham as tr
from cvd.training import manuscript as ms

CFG = yaml.safe_load(open(ROOT / "configs/framingham_manuscript.yaml"))
MANUSCRIPT = [n for n, s in {**CFG["models"], **CFG["conditional_models"]}.items() if s["kind"] == "manuscript"]
FAST = copy.deepcopy(CFG)
FAST["dataset"]["expected"] = None
FAST["models"] |= FAST["conditional_models"]
FAST["manuscript"].update(max_epochs=2, patience=2)
FAST["network"].update(max_epochs=20, patience=5)
FAST["evaluation"].update(seeds=[101], inner_folds=2, bootstrap=50)
for _s in FAST["models"].values():
    _s["grid"] = {k: v[:1] for k, v in _s["grid"].items()}


def cohort(tmp, n=240, **kw):
    artificial(n, **kw).to_csv(tmp / "d.csv", index=False)
    return data.load(tmp / "d.csv", FAST["dataset"])


def select(name, X, y, info, out, cfg=FAST, fold=0):
    train, _ = data.outer_split(y, 101, fold, 5)
    return tr.select(cfg, name, 101, fold, X.iloc[train], y[train], info["sha256"], out)


def model(name="proposed", seed=0, **cfg):
    return ms.ManuscriptModel(FAST["models"][name], {"dropout": 0.3, "weight_decay": 1e-4}, {**FAST["manuscript"], **cfg}, seed)


# ------------------------------------------------------------ mini-batches

@pytest.mark.parametrize("options", [{}, {"gat_layers": 1}])
@pytest.mark.parametrize("weighted", [False, True])
def test_a_batch_gets_the_same_answer_from_its_neighbourhood_as_from_the_whole_graph(options, weighted):
    r = np.random.default_rng(0)
    real, synthetic = r.normal(size=(150, 15)), r.normal(size=(60, 15))
    e, w = patient_edges(real, synthetic)
    x, m = torch.tensor(np.vstack([real, synthetic])), FraminghamNet(**options).double().eval()
    weight = lambda v: torch.tensor(v) if weighted else None
    whole = m(x, torch.tensor(e), torch.arange(210), weight(w))[0]
    near = ms.Neighbourhood(e, w, 210)
    for batch in np.array_split(r.permutation(210), 7):
        nodes, edges, target, cut = near.cut(batch)
        assert len(nodes) < 210
        torch.testing.assert_close(m(x[nodes], torch.tensor(edges), torch.tensor(target), weight(cut))[0], whole[batch])


def test_every_training_row_is_used_once_per_epoch(monkeypatch):
    r = np.random.default_rng(1)
    Z, y, seen, real = r.normal(size=(100, 15)), r.integers(0, 2, 100), [], ms.Neighbourhood.cut
    monkeypatch.setattr(ms.Neighbourhood, "cut", lambda self, b: seen.append(b) or real(self, b))
    model().fit(Z, y, Z[:80], epochs=3)
    assert [len(b) for b in seen] == [32, 32, 32, 4] * 3
    epochs = [np.concatenate(seen[i:i + 4]) for i in (0, 4, 8)]
    assert all(sorted(e) == list(range(100)) for e in epochs) and not np.array_equal(epochs[0], epochs[1])


def test_early_stopping_keeps_the_best_epoch_and_training_can_learn():
    r = np.random.default_rng(2)
    Z = r.normal(size=(400, 15))
    y = (Z[:, 0] + Z[:, 1] + .3 * r.normal(size=400) > 0).astype(int)
    m = model(max_epochs=12, patience=3).fit(Z[:300], y[:300], Z[:300], validation=(Z[300:], Z[300:], y[300:]))
    losses = [h[2] for h in m.history]
    assert m.epochs == int(np.argmin(losses)) + 1 and len(losses) <= m.epochs + 3
    s = m.score(Z[300:])[0]
    again = ms.focal_bce(torch.tensor(s), torch.tensor(y[300:], dtype=torch.double)).item()
    assert again == pytest.approx(min(losses), abs=1e-6) and roc_auc_score(y[300:], s) > .9


def test_class_weights_enter_the_loss_and_only_there(monkeypatch):
    r, seen, real = np.random.default_rng(3), [], ms.focal_bce
    Z, y = r.normal(size=(64, 15)), np.r_[np.ones(16, int), np.zeros(48, int)]
    monkeypatch.setattr(ms, "focal_bce", lambda s, t, weight=None: seen.append((t, weight)) or real(s, t, weight=weight))
    model("class_weights").fit(Z, y, Z, epochs=1)
    assert all(torch.allclose(w, torch.where(t == 1, 2., 2 / 3)) for t, w in seen)
    seen.clear()
    model("proposed").fit(Z, y, Z, epochs=1)
    assert all(w is None for _, w in seen)


# ------------------------------------------------------------ leakage

def test_only_fitting_rows_reach_scaler_smote_and_graph(tmp_path, monkeypatch):
    X, y, info = cohort(tmp_path)
    train, _ = data.outer_split(y, 101, 0, 5)
    fits, sm, graphs = [], [], []
    fit, smote, edges, real = data.Preprocessor.fit, data.plain_smote_training_rows, ms.patient_edges, tr.make_model
    monkeypatch.setattr(data.Preprocessor, "fit", lambda self, A: fits.append(list(A.index)) or fit(self, A))
    monkeypatch.setattr(data, "plain_smote_training_rows", lambda Z, *a: sm.append(len(Z)) or smote(Z, *a))
    monkeypatch.setattr(ms, "patient_edges", lambda S, R, *a: graphs.append((len(fits), len(S))) or edges(S, R, *a))
    select("proposed", X, y, info, tmp_path)
    tr.freeze_selections(tmp_path, [("proposed", 101, 0)])
    tr.run_test(FAST, "proposed", 101, 0, X, y, info, tmp_path, lock_for(FAST, tmp_path))
    inner = [sorted(train[a]) for a, _ in StratifiedKFold(2, shuffle=True, random_state=10100).split(train, y[train])]
    assert [sorted(f) for f in fits] == inner + [sorted(train)]
    assert sm == [len(f) for f in fits] and all(n == len(fits[i - 1]) for i, n in graphs) and len(graphs) >= 8


def test_corrupted_test_and_unknown_patients_change_nothing_that_was_chosen(tmp_path):
    X, y, info = cohort(tmp_path)
    train, test = data.outer_split(y, 101, 0, 5)
    X2, y2 = X.copy(), y.copy()
    X2.iloc[test] = X2.iloc[test] * 50 + 7
    y2[test] = 1 - y2[test]
    for d, A, b in (("a", X, y), ("b", X2, y2)):
        tr.select(FAST, "proposed", 101, 0, A.iloc[train], b[train], info["sha256"], tmp_path / d)
        tr.freeze_selections(tmp_path / d, [("proposed", 101, 0)])
        tr.run_test(FAST, "proposed", 101, 0, A if d == "a" else X2, y, info if d == "a" else
                    {**info, "unknown_outcome": info["unknown_outcome"] * 9}, tmp_path / d, lock_for(FAST, tmp_path))
    a, b = (read(tmp_path / d, "proposed") for d in "ab")
    for key in ("chosen", "epochs", "calibration", "thresholds", "candidates"):
        assert a[key] == b[key], key
    A, B = (torch.load(tr.run_dir(tmp_path / d, "proposed", 101, 0) / "checkpoint.pt", weights_only=False)["state"] for d in "ab")
    assert all(torch.equal(A[k], B[k]) for k in A)


def test_a_test_patient_cannot_change_another_prediction():
    r = np.random.default_rng(4)
    Z, y, V = r.normal(size=(120, 15)), r.integers(0, 2, 120), r.normal(size=(30, 15))
    m = model().fit(Z, y, Z[:90], epochs=1)
    W = V.copy()
    W[1:] = W[1:] * 20 + 3
    assert m.score(V)[0][0] == pytest.approx(m.score(W)[0][0], abs=1e-6) == pytest.approx(m.score(V[:1])[0][0], abs=1e-6)


def test_synthetic_patients_are_never_evaluated_and_never_send(tmp_path):
    X, y, info = cohort(tmp_path)
    Z, t, S, _, _, _ = tr.prepare(FAST, "proposed", {}, X, y, [], 0)
    assert len(Z) > len(S) == len(X) and t.sum() * 2 == len(t) and patient_edges(S, Z[len(S):])[0][0].max() < len(S)
    select("proposed", X, y, info, tmp_path)
    p = read(tmp_path, "proposed", "inner_predictions.csv")
    train, _ = data.outer_split(y, 101, 0, 5)
    assert sorted(p.row_id) == sorted(train) and p.y_true.sum() == y[train].sum()
    with pytest.raises(ValueError, match="real patients must come first"):
        model().fit(Z[::-1], t, S, epochs=1)


def test_published_smote_interpolates_and_the_categorical_version_does_not(tmp_path):
    X, y, _ = cohort(tmp_path)
    part = lambda name: tr.prepare(FAST, name, {}, X, y, [], 0)
    j = data.feature_names(FAST["dataset"]).index("male")
    for name, valid in (("proposed", False), ("smote_categorical", True)):
        Z, _, S, *_ = part(name)
        assert (set(Z[:, j]) <= set(S[:, j])) == valid
    for name in ("no_resampling", "class_weights"):
        Z, t, S, *_ = part(name)
        assert len(Z) == len(S) and np.array_equal(t, y)


def test_random_neighbours_keep_the_graph_rules():
    r = np.random.default_rng(5)
    S, R = r.normal(size=(60, 15)), r.normal(size=(20, 15))
    a, b = patient_edges(S, R)[0], patient_edges(S, R, neighbours="random", seed=1)[0]
    assert b[0].max() < 60 and (b[0] != b[1]).all() and (np.bincount(b[1])[60:] == 5).all() and (np.bincount(b[1])[:60] >= 5).all()
    assert len({*map(tuple, a.T)} & {*map(tuple, b.T)}) < .5 * b.shape[1]
    with pytest.raises(ValueError):
        patient_edges(S, R, neighbours="other")


@pytest.mark.parametrize("fold_count", [5])
def test_random_labels_score_at_chance(tmp_path, fold_count):
    X, y, info = cohort(tmp_path, n=1000, signal=0.0)
    jobs = [("proposed", 101, f) for f in range(fold_count)]
    for _, _, f in jobs:
        select("proposed", X, y, info, tmp_path, fold=f)
    tr.freeze_selections(tmp_path, jobs)
    auc = []
    for j in jobs:
        tr.run_test(FAST, *j, X, y, info, tmp_path, lock_for(FAST, tmp_path))
        d = read(tmp_path, "proposed", "predictions.csv", fold=j[2])
        auc.append(roc_auc_score(d.y_true, d.score))
    assert abs(np.mean(auc) - .5) < .08, auc


# ------------------------------------------------------------ every model, lock, reproducibility

@pytest.mark.parametrize("name", list(FAST["models"]))
def test_every_model_completes_and_test_folds_need_the_lock(tmp_path, name):
    X, y, info = cohort(tmp_path)
    select(name, X, y, info, tmp_path)
    args = (FAST, name, 101, 0, X, y, info, tmp_path)
    with pytest.raises(PermissionError, match="the protocol is not frozen"):
        tr.run_test(*args, None)
    lock = lock_for(FAST, tmp_path)
    with pytest.raises(PermissionError, match="selections are not frozen"):
        tr.run_test(*args, lock)
    folder = tr.run_dir(tmp_path, name, 101, 0)
    assert not (folder / "predictions.csv").exists() and not (folder / "unknown_outcome.csv").exists()
    tr.freeze_selections(tmp_path, [(name, 101, 0)])
    assert tr.run_test(*args, lock) == "ran"
    p, run, u = read(tmp_path, name, "predictions.csv"), read(tmp_path, name, "run.json"), read(tmp_path, name, "unknown_outcome.csv")
    assert np.array_equal(p.row_id, data.outer_split(y, 101, 0, 5)[1]) and p.prob.between(0, 1).all()
    assert len(u) == len(info["unknown_outcome"]) and np.isfinite(u.score).all()
    assert {"environment", "protocol", "data_sha256", "chosen"} <= set(run)
    if FAST["models"][name]["kind"] != "manuscript":
        return
    h = read(tmp_path, name, "refit_history.csv")
    assert len(h) == run["epochs"] and np.isfinite(h.train_loss).all()


def test_changed_training_settings_break_the_lock(tmp_path):
    X, y, info = cohort(tmp_path)
    select("proposed", X, y, info, tmp_path)
    tr.freeze_selections(tmp_path, [("proposed", 101, 0)])
    other = copy.deepcopy(FAST)
    other["manuscript"]["lr"] = .01
    with pytest.raises(PermissionError, match="config_sha256"):
        tr.run_test(other, "proposed", 101, 0, X, y, info, tmp_path, lock_for(FAST, tmp_path))
    with pytest.raises(RuntimeError, match="another configuration"):
        select("proposed", X, y, info, tmp_path, cfg=other)


def test_repeating_a_run_gives_identical_files_and_the_checkpoint_reloads(tmp_path):
    X, y, info = cohort(tmp_path)
    for d in "ab":
        select("proposed", X, y, info, tmp_path / d)
        tr.freeze_selections(tmp_path / d, [("proposed", 101, 0)])
        tr.run_test(FAST, "proposed", 101, 0, X, y, info, tmp_path / d, lock_for(FAST, tmp_path))
    a, b = (tr.run_dir(tmp_path / d, "proposed", 101, 0) for d in "ab")
    for f in ("inner_predictions.csv", "predictions.csv", "unknown_outcome.csv", "refit_history.csv"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    import joblib
    prep, ck = joblib.load(a / "preprocessing.joblib"), torch.load(a / "checkpoint.pt", weights_only=False)
    m = model().build(ck["senders"], ck["senders"])
    m.model.load_state_dict(ck["state"])
    p = pd.read_csv(a / "predictions.csv")
    np.testing.assert_allclose(m.score(prep.transform(X.iloc[p.row_id]))[0], p.score, atol=1e-6)


def test_configuration_changes_one_thing_per_ablation():
    base = CFG["models"]["proposed"]
    allowed = {"scales_fixed": "options", "no_gat": "options", "mlp_branch": "options", "one_copy": "options", "mean_pooling": "options",
               "no_resampling": "imbalance", "class_weights": "imbalance", "proposed_tuned": "grid"}
    for name in MANUSCRIPT:
        if name in CFG["models"] and name != "proposed":
            s = CFG["models"][name]
            assert {k for k in s.keys() | base.keys() if s.get(k) != base.get(k)} == {allowed[name]}, name
            assert len(s.get("options", {})) == (allowed[name] == "options")
    assert all((s["imputation"], s["scaling"]) == ("iterative", "robust") for s in CFG["models"].values())


# ------------------------------------------------------------ unknown outcomes and early deaths

def test_every_assignment_matches_scikit_learn():
    r = np.random.default_rng(6)
    y, s, u = r.integers(0, 2, 60), r.normal(size=60).round(1), r.normal(size=5).round(1)
    got = sens.every_assignment(y, s, u, .2)
    for i, z in enumerate(itertools.product((0, 1), repeat=5)):
        z = np.array(z[::-1])                                                   # first unknown patient changes fastest
        assert got[i] == pytest.approx(roc_auc_score(np.r_[y, z], np.r_[s, u], sample_weight=np.r_[np.ones(60), np.full(5, .2)]))


def test_sensitivity_analyses_by_hand():
    st = np.array([oc.CHD, oc.CHD, oc.DIED, oc.LATER, oc.NONE])
    d = pd.DataFrame({"row_id": range(5), "y_true": [1, 1, 0, 0, 0], "score": [3., 1., 2., 0., 1.5], "status": st})
    out, _ = sens.analyses(d, np.array([4.]), 5, np.array([1, 1, 1, 2., 0]))
    assert out["main analysis"] == pytest.approx(4 / 6) and out["S4 without early deaths"] == pytest.approx(3 / 4)
    assert out["S5 CHD or death"] == pytest.approx(5 / 6) and out["S7 CHD versus early death"] == pytest.approx(1 / 2)
    assert out["S7 CHD versus alive without CHD"] == pytest.approx(3 / 4) and out["S3 censoring weights"] == pytest.approx(5 / 6)
    assert out["S1 all unknown without CHD"] == pytest.approx(4 / 6.4) and out["S2 all unknown with CHD"] == pytest.approx(4.6 / 6.6)


def test_final_pipeline_end_to_end(tmp_path):
    artificial(240).to_csv(tmp_path / "d.csv", index=False)
    cfg = copy.deepcopy(FAST)
    cfg["models"] = {k: cfg["models"][k] for k in ("logreg", "mlp", "proposed", "scales_fixed")}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    n = len(data.load(tmp_path / "d.csv", cfg["dataset"])[1])
    pd.DataFrame({"weight": np.ones(n)}).to_csv(tmp_path / "w.csv", index=False)

    def cli(*args):
        return subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts/run_framingham.py"), "final", "--data", str(tmp_path / "d.csv"), "--config",
                               str(tmp_path / "c.yaml"), "--out", str(tmp_path / "o"), "--jobs", "2", *args], capture_output=True, text=True)
    refused = cli()
    assert refused.returncode and "not frozen" in refused.stderr and not (tmp_path / "o").exists()
    r = cli("--lock", str(lock_for(cfg, tmp_path)), "--censoring-weights", str(tmp_path / "w.csv"))
    assert r.returncode == 0, r.stderr
    assert "TEST DATA" in r.stdout and "test folds: 20 ran" in r.stdout
    t = pd.read_csv(tmp_path / "o/tables/outcome_sensitivity.csv").set_index(["model", "analysis"]).auroc
    m = pd.read_csv(tmp_path / "o/tables/metrics.csv").set_index(["model", "metric"]).estimate
    for name in cfg["models"]:
        assert t[name, "main analysis"] == pytest.approx(m[name, "auroc"]) == pytest.approx(t[name, "S3 censoring weights"])
        assert t[name, "S6 lowest possible"] <= min(t[name, "S1 all unknown without CHD"], t[name, "S2 all unknown with CHD"])
    assert ("proposed - mlp", "S6 highest possible") in t.index
    c = pd.read_csv(tmp_path / "o/tables/comparisons.csv")
    assert (c.role == "primary").sum() == 1 and (c.role == "secondary").sum() == 2
