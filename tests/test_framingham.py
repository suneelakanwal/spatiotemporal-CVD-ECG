"""Checks on the pipeline's guarantees, using an artificial file. No result here describes real patients."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd.data import framingham as data  # noqa: E402
from cvd.evaluation import framingham as ev  # noqa: E402
from cvd.graphs.knn import build_neighbours  # noqa: E402
from cvd.training import framingham as tr  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/framingham.yaml"))
FAST = copy.deepcopy(CFG)
FAST["dataset"]["expected"] = None
FAST["network"].update(max_epochs=60, patience=10)
FAST["evaluation"].update(seeds=[0], bootstrap=200)
DS = FAST["dataset"]


def artificial(n=600, seed=0, signal=1.0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({c: r.normal(50, 10, n) for c in DS["continuous"]})
    d["education"] = r.integers(1, 5, n)
    for c in DS["binary"]:
        d[c] = r.integers(0, 2, n)
    logit = signal * (d.age - 50) / 10 - 1.7
    d["TenYearCHD"] = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    d.loc[r.choice(n, n // 10, False), "glucose"] = np.nan
    return d


def loaded(tmp_path, **kw):
    f = tmp_path / "d.csv"
    artificial(**kw).to_csv(f, index=False)
    return data.load(f, DS)


def test_wrong_file_or_missing_labels_stop_the_run(tmp_path):
    d = artificial()
    f = tmp_path / "d.csv"
    d.to_csv(f, index=False)
    with pytest.raises(ValueError, match="not the expected"):
        data.load(f, CFG["dataset"])
    d.drop(columns="TenYearCHD").to_csv(f, index=False)
    with pytest.raises(ValueError, match="unexpected columns"):
        data.load(f, DS)
    d.assign(TenYearCHD=np.nan).to_csv(f, index=False)
    with pytest.raises(ValueError):
        data.load(f, DS)


def test_partitions(tmp_path):
    _, y, _ = loaded(tmp_path)
    tested = []
    for fold in range(5):
        p = data.split(y, 3, fold, 5, 0.2)
        assert not set(p["train"]) & set(p["val"]) and not set(p["train"]) & set(p["test"])
        assert not set(p["val"]) & set(p["test"])
        rates = [y[i].mean() for i in p.values()]
        assert max(rates) - min(rates) < 0.02
        tested += list(p["test"])
    assert sorted(tested) == list(range(len(y)))


def test_smote_adds_only_plausible_discrete_values(tmp_path):
    X, y, _ = loaded(tmp_path)
    Z = data.make_preprocessor(DS).fit_transform(X)
    A, b = data.smote_training_rows(Z, y, DS, 0)
    assert (b == 0).sum() == (b == 1).sum() and np.allclose(A[:len(Z)], Z)
    for j in range(len(DS["continuous"]), Z.shape[1]):
        assert set(np.unique(A[:, j])) == set(np.unique(Z[:, j]))


def test_missing_cigarettes_use_smokers_only(tmp_path):
    X, _, _ = loaded(tmp_path)
    X["cigsPerDay"] = np.where(X.currentSmoker == 1, 20.0, 0.0)
    i = X.index[X.currentSmoker == 1][0]
    X.loc[i, "cigsPerDay"] = np.nan
    assert data.SmokerCigsImputer().fit(X).transform(X).loc[i, "cigsPerDay"] == 20


def test_graph_neighbours_are_training_patients_and_handle_duplicates():
    r = np.random.default_rng(0)
    A = np.repeat(r.normal(size=(20, 3)), 4, axis=0)  # every patient appears four times
    t = build_neighbours(A, r.normal(size=(15, 3)), 5)
    assert t.shape == (95, 6) and (t[:, 0] == np.arange(95)).all() and t[:, 1:].max() < 80
    assert all(i not in row[1:] and len(set(row)) == 6 for i, row in enumerate(t))


@pytest.mark.parametrize("name", ["gat", "fusion_concat", "fusion_fixed", "fusion_scalar", "fusion_gate"])
def test_held_out_patients_do_not_affect_each_other(name):
    r = np.random.default_rng(0)
    A, B = r.normal(size=(100, 15)), r.normal(size=(30, 15))
    m = tr.NetworkRunner(FAST["models"][name], {"k": 5, "weight_decay": 0}, FAST["network"], A, 0)
    together = m.predict(B)[0]
    alone = np.concatenate([m.predict(B[i:i + 1])[0] for i in range(len(B))])
    assert np.allclose(together, alone, atol=1e-5)
    # Training patients' own outputs do not change when held-out patients are attached.
    x, nbr, start = m.inputs(B)
    x0, nbr0, _ = m.inputs(None)
    with torch.no_grad():
        assert torch.allclose(m.model(x, nbr)[0][:start], m.model(x0, nbr0)[0], atol=1e-5)


def test_fusion_rules_start_equal_and_can_learn():
    r = np.random.default_rng(0)
    A = r.normal(size=(100, 15))
    hp = {"k": 5, "weight_decay": 0}
    y = (A[:, 0] > 0).astype(int)
    fixed, scalar = (tr.NetworkRunner(FAST["models"][n], hp, FAST["network"], A, 0) for n in ("fusion_fixed", "fusion_scalar"))
    assert np.allclose(fixed.predict(A)[0], scalar.predict(A)[0], atol=1e-6)
    scalar.fit(y, A[:30], y[:30], 1.0)
    assert not np.allclose(scalar.model.fusion.w.detach(), 1.0)
    gate = tr.NetworkRunner(FAST["models"]["fusion_gate"], hp, FAST["network"], A, 0)
    assert np.allclose(gate.predict(A)[1].sum(1), 1, atol=1e-6)


@pytest.mark.parametrize("name", ["logreg_smote", "fusion_gate", "bilstm_t5"])
def test_test_fold_cannot_influence_the_model(tmp_path, name):
    """Corrupt the test patients' features and labels: threshold, tuning and weights must not move."""
    X, y, info = loaded(tmp_path)
    test = data.split(y, 0, 0, 5, 0.2)["test"]
    X2, y2 = X.copy(), y.copy()
    X2.iloc[test] = X2.iloc[test] * 50 + 7
    pos, neg = test[y[test] == 1], test[y[test] == 0][:(y[test] == 1).sum()]
    y2[pos], y2[neg] = 0, 1  # swapped labels, same class totals
    fixed = data.split(y, 0, 0, 5, 0.2)
    orig = data.split
    try:
        data.split = lambda *a, **k: fixed
        tr.run_one(FAST, name, 0, 0, X, y, info, tmp_path / "a")
        tr.run_one(FAST, name, 0, 0, X2, y2, info, tmp_path / "b")
    finally:
        data.split = orig
    a, b = (json.loads((tmp_path / q / "runs" / name / "seed0_fold0/run.json").read_text()) for q in "ab")
    for key in ("threshold", "grid", "chosen", "best_epoch", "platt_slope"):
        assert a[key] == b[key], key


def test_same_seed_gives_same_predictions_and_resume_is_guarded(tmp_path):
    X, y, info = loaded(tmp_path)
    f = "runs/fusion_gate/seed0_fold1/predictions.csv"
    for d in "ab":
        assert tr.run_one(FAST, "fusion_gate", 0, 1, X, y, info, tmp_path / d) == "ran"
    assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()
    assert tr.run_one(FAST, "fusion_gate", 0, 1, X, y, info, tmp_path / "a") == "skipped"
    other = copy.deepcopy(FAST)
    other["network"]["hidden"] = 16
    with pytest.raises(RuntimeError, match="another configuration"):
        tr.run_one(other, "fusion_gate", 0, 1, X, y, info, tmp_path / "a")


def test_random_labels_score_at_chance(tmp_path):
    """A pipeline that leaks scores above 0.5 when there is nothing to learn."""
    X, y, info = loaded(tmp_path, n=2000, signal=0.0)
    for name in ("logreg_smote", "fusion_gate"):
        aucs = []
        for fold in range(5):
            tr.run_one(FAST, name, 0, fold, X, y, info, tmp_path)
            d = pd.read_csv(tmp_path / f"runs/{name}/seed0_fold{fold}/predictions.csv")
            aucs.append(roc_auc_score(d.y_true, d.score))
        assert abs(np.mean(aucs) - 0.5) < 0.06, (name, aucs)


def test_statistics():
    r = np.random.default_rng(0)
    d = pd.DataFrame({"row_id": range(300), "y_true": r.integers(0, 2, 300), "score": r.normal(size=300).round(1)})
    b = ev.bootstrap_auroc({"m": [d]}, 300, 300)["m"]
    c = np.random.default_rng(0).multinomial(300, np.full(300, 1 / 300), size=300)
    assert np.allclose(b[:5], [roc_auc_score(d.y_true, d.score, sample_weight=c[i]) for i in range(5)], atol=1e-5)
    assert np.allclose(ev.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_command_line_end_to_end(tmp_path):
    artificial().to_csv(tmp_path / "d.csv", index=False)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(FAST))
    cmd = [sys.executable, str(ROOT / "scripts/run_framingham.py"), "--data", str(tmp_path / "d.csv"), "--out",
           str(tmp_path / "o"), "--config", str(tmp_path / "c.yaml"), "--models", "logreg", "mlp", "fusion_gate", "--jobs", "2"]
    first = subprocess.run(cmd, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert "TEST DATA" in first.stdout and "15 new runs" in first.stdout
    assert "0 new runs, 15 already finished" in subprocess.run(cmd, capture_output=True, text=True).stdout
    cm = pd.read_csv(tmp_path / "o/tables/confusion_matrices.csv", index_col=0)
    assert (cm.sum(axis=1) == 600).all()
