"""Training, interruption, test lock, leakage and evaluation for PTB-XL. Artificial recordings only."""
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
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from make_artificial_ptbxl import make  # noqa: E402
from cvd import protocol  # noqa: E402
from cvd.data import ptbxl as px  # noqa: E402
from cvd.evaluation import ptbxl as ev  # noqa: E402
from cvd.models import ecg_baselines as eb  # noqa: E402
from cvd.training import ptbxl as tr  # noqa: E402
from cvd.training.framingham import freeze_selections  # noqa: E402

torch.set_num_threads(1)
CFG = yaml.safe_load(open(ROOT / "configs/ptbxl_manuscript.yaml"))
FAST = copy.deepcopy(CFG)
FAST["dataset"]["verify"] = False
FAST["models"] |= FAST["conditional_models"]
FAST["training"].update(max_epochs=2)
FAST["evaluation"].update(seeds=[201], bootstrap=40)
RESNET = {"network": "resnet1d_wang", "loss": "bce", "training": {"lr": .01, "weight_decay": .01, "batch": 128, "patience": None, "one_cycle": True}}


@pytest.fixture(scope="session")
def folder(tmp_path_factory):
    f = tmp_path_factory.mktemp("ecg")
    make(f, 16, 20, 20)
    return f


def lock_for(cfg, tmp):
    p = Path(tmp) / "lock.json"
    if not p.exists():
        protocol.freeze(cfg, "automated test", p)
    return p


def trained(folder, out, name, cfg=FAST, seed=201):
    data, sha = tr.load(folder, cfg, ["train", "validation"])
    tr.train(cfg, name, seed, data, sha, out)
    return tr.folder_of(out, name, seed)


def evaluated(folder, out, name, cfg=FAST, seed=201):
    lock = lock_for(cfg, out)
    freeze_selections(out, [(name, seed, 10)])
    data, sha = tr.load(folder, cfg, ["test"], lock=lock)
    return tr.test(cfg, name, seed, data["test"], sha, out, lock)


# ------------------------------------------------------------ inputs and baselines

def test_gpu_inputs_equal_the_tested_reference(folder):
    data, _ = tr.load(folder, FAST, ["validation"])
    p, raw = data["validation"], np.load(folder / "signals_100hz.npy")[16:36] / 1000
    reference = px.windows(px.bandpass(raw))[p.keep]
    np.testing.assert_allclose(p.windows(torch.arange(len(p))).numpy(), reference, atol=1e-6)
    z, f = px.network_inputs(reference)
    a, b = tr.network_inputs(p.windows(torch.arange(len(p))))
    np.testing.assert_allclose(a, z, atol=2e-4)
    np.testing.assert_allclose(b, f, atol=1e-5)
    noise = np.random.default_rng(0).normal(size=reference.shape)
    a, b = tr.network_inputs(torch.tensor(reference), torch.tensor(noise))
    z, f = px.network_inputs(reference + .01 * noise)
    np.testing.assert_allclose(a, z, atol=1e-6)
    np.testing.assert_allclose(b, f, atol=1e-6)


def test_resnet_matches_the_benchmark_description():
    m, x = eb.ResNet1dWang(5), torch.randn(3, 200, 12)
    conv = 12 * 128 * 7 + 3 * (128 * 128 * 5 + 128 * 128 * 3) + 2 * 128 * 128
    norm = 2 * (128 * (1 + 3 * 2 + 2) + 256 + 128)
    assert sum(p.numel() for p in m.parameters()) == conv + norm + 256 * 128 + 128 + 128 * 5 + 5
    assert m.body(x.transpose(1, 2)).shape == (3, 128, 50) and m(x).shape == (3, 5)


@pytest.mark.parametrize("kind", ["resnet1d_wang", "conv_bilstm", "transformer"])
def test_baselines_use_every_weight_and_depend_on_the_order_of_time(kind):
    m, x = tr.Classifier({"network": kind}, 0, "cpu"), torch.randn(4, 200, 12)
    m(x).square().sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.net.parameters())
    m.net.eval()
    assert not torch.allclose(m(x), m(x[:, torch.randperm(200)]), atol=1e-3)


# ------------------------------------------------------------ test lock and leakage

def test_fold_10_is_not_read_without_the_lock(folder, tmp_path, monkeypatch):
    read, real = [], tr.Part
    monkeypatch.setattr(tr, "Part", lambda raw, Y, ids, *a: read.extend(ids) or real(raw, Y, ids, *a))
    with pytest.raises(PermissionError, match="the protocol is not frozen"):
        tr.load(folder, FAST, ["train", "test"])
    assert not read
    data, sha = tr.load(folder, FAST, ["train", "validation"])
    assert sorted(read) == list(range(1, 37))                                    # recordings 37-56 are fold 10
    with pytest.raises(PermissionError, match="nothing else"):
        tr.train(FAST, "lead_statistics", 201, {**data, "test": data["train"]}, sha, tmp_path)


def test_every_way_around_the_lock_is_refused(folder, tmp_path):
    f = trained(folder, tmp_path, "lead_statistics")
    lock = lock_for(FAST, tmp_path)
    data, sha = tr.load(folder, FAST, ["test"], lock=lock)
    go = lambda cfg=FAST, lock=lock: tr.test(cfg, "lead_statistics", 201, data["test"], sha, tmp_path, lock)
    with pytest.raises(PermissionError, match="the protocol is not frozen"):
        go(lock=None)
    with pytest.raises(PermissionError, match="selections are not frozen"):
        go()
    with pytest.raises(PermissionError, match="unfinished"):
        freeze_selections(tmp_path, [("lead_statistics", 201, 10), ("resnet", 201, 10)])
    freeze_selections(tmp_path, [("lead_statistics", 201, 10)])
    other = copy.deepcopy(FAST)
    other["training"]["lr"] = 1
    with pytest.raises(PermissionError, match="config_sha256"):
        go(other)
    weights, choice = (f / "model.joblib").read_bytes(), (f / "selection.json").read_text()
    (f / "model.joblib").write_bytes(weights + b" ")
    with pytest.raises(PermissionError, match="trained model differs"):
        go()
    (f / "model.joblib").write_bytes(weights)
    (f / "selection.json").write_text(choice.replace('"seed": 201', '"seed": 202'))
    with pytest.raises(PermissionError, match="differs from the frozen"):
        go()
    assert not (f / "predictions.csv").exists()
    (f / "selection.json").write_text(choice)
    assert go() == "ran" and go() == "skipped"


def test_corrupted_test_fold_changes_nothing_in_training(folder, tmp_path):
    bad = tmp_path / "bad"
    make(bad, 16, 20, 20)
    x = np.load(bad / "signals_100hz.npy")
    x[36:] = 12345
    np.save(bad / "signals_100hz.npy", x)
    a, b = trained(folder, tmp_path / "a", "cnn_bilstm"), trained(bad, tmp_path / "b", "cnn_bilstm")
    assert (a / "validation_predictions.csv").read_bytes() == (b / "validation_predictions.csv").read_bytes()
    A, B = (json.loads((f / "selection.json").read_text()) for f in (a, b))
    assert (A["thresholds"], A["calibration"], A["epochs"]) == (B["thresholds"], B["calibration"], B["epochs"])


def test_scaler_and_updates_use_training_windows_only(folder, tmp_path, monkeypatch):
    fits, real = [], px.LeadScaler.fit
    monkeypatch.setattr(px.LeadScaler, "fit", lambda self, f: fits.append(f.copy()) or real(self, f))
    data, sha = tr.load(folder, FAST, ["train", "validation"])
    tr.train({**FAST, "training": {**FAST["training"], "max_epochs": 1}}, "no_bilstm", 201, data, sha, tmp_path)
    p = data["train"]
    assert len(fits) == 1
    np.testing.assert_allclose(fits[0], tr.network_inputs(p.windows(torch.arange(len(p))))[1])


def test_noise_is_added_in_training_only_and_changes_every_epoch(folder, tmp_path, monkeypatch):
    seen, real = [], tr.network_inputs
    monkeypatch.setattr(tr, "network_inputs", lambda x, noise=None: seen.append((torch.is_grad_enabled() and x.shape[0] <= 32, noise)) or real(x, noise))
    trained(folder, tmp_path, "cnn_bilstm")
    noisy = [n for _, n in seen if n is not None]
    assert len(noisy) == 10 and any(n is None for _, n in seen)                  # 144 windows: 5 batches in each of 2 epochs
    assert not torch.equal(noisy[0], noisy[5]) and abs(torch.cat([n.flatten() for n in noisy]).std() - 1) < .01


def test_calibration_and_thresholds_come_from_fold_9(folder, tmp_path):
    f = trained(folder, tmp_path, "lead_statistics")
    evaluated(folder, tmp_path, "lead_statistics")
    s, d, v = json.loads((f / "selection.json").read_text()), pd.read_csv(f / "predictions.csv"), pd.read_csv(f / "validation_predictions.csv")
    data, _ = tr.load(folder, FAST, ["validation"])
    y, score = data["validation"].Y[:, 1], tr.log_odds(v.raw_MI.to_numpy())
    a, b = s["calibration"][1]
    assert (a, b) == pytest.approx(tr.fit_calibration(y, score))
    np.testing.assert_allclose(d.prob_MI, 1 / (1 + np.exp(-(a * d.score_MI + b))))
    for t, cut in s["thresholds"][1].items():
        assert ((d.prob_MI >= cut) == d[f"flag_{t}_MI"]).all()
    assert d.score_NORM.equals(d.score_NORM_ONLY) and (d.y_NORM_ONLY <= d.y_NORM).all() and d.y_NORM_ONLY.sum() < d.y_NORM.sum()


def test_the_secondary_task_keeps_signals_and_labels_together(folder):
    p = tr.load(folder, FAST, ["validation"])[0]["validation"]
    q, y = tr.for_task(p, {"task": "single_label"})
    assert len(q.ids) == (p.Y.sum(1) == 1).sum() == 12
    for i, e in enumerate(q.ids):
        j = list(p.ids).index(e)
        assert y[i] == p.Y[j].argmax() and p.Y[j].sum() == 1 and q.patients[i] == p.patients[j]
        a, b = torch.tensor(np.flatnonzero(q.recording == i)), torch.tensor(np.flatnonzero(p.recording == j))
        assert torch.equal(q.windows(a), p.windows(b))


# ------------------------------------------------------------ training

def test_early_stopping_and_the_kept_epoch(folder, tmp_path):
    cfg = copy.deepcopy(FAST)
    cfg["training"].update(max_epochs=30, patience=2, lr=.02)
    f = trained(folder, tmp_path, "cnn_bilstm", cfg)
    h, s = pd.read_csv(f / "history.csv"), json.loads((f / "selection.json").read_text())
    assert s["epochs"] == h.val_loss.idxmin() + 1 and len(h) == min(30, s["epochs"] + 2) and not (f / "state.pt").exists()
    data, _ = tr.load(folder, cfg, ["validation"])
    m = tr.restore(cfg["models"]["cnn_bilstm"], 201, f, "cpu")
    p, y = tr.for_task(data["validation"], cfg["models"]["cnn_bilstm"])
    assert tr.focal_bce(tr.window_logits(m, p), y[torch.tensor(p.recording)]).item() == pytest.approx(h.val_loss.min(), abs=1e-6)


@pytest.mark.parametrize("name", ["cnn_bilstm", "resnet", "proposed"])
def test_an_interrupted_run_continues_to_the_identical_result(folder, tmp_path, name, monkeypatch):
    a = trained(folder, tmp_path / "a", name)
    real = tr._save

    def stop(obj, path):
        real(obj, path)
        if path.name == "state.pt":
            raise KeyboardInterrupt
    monkeypatch.setattr(tr, "_save", stop)
    with pytest.raises(KeyboardInterrupt):
        trained(folder, tmp_path / "b", name)
    monkeypatch.setattr(tr, "_save", real)
    assert not (tr.folder_of(tmp_path / "b", name, 201) / "selection.json").exists()
    torch.randn(5)
    b = trained(folder, tmp_path / "b", name)
    A, B = (torch.load(f / "model.pt", weights_only=True)["net"] for f in (a, b))
    assert all(torch.equal(A[k], B[k]) for k in A)
    assert (a / "validation_predictions.csv").read_bytes() == (b / "validation_predictions.csv").read_bytes()
    assert len(pd.read_csv(b / "history.csv")) == 2


def test_saved_state_of_other_settings_is_refused(folder, tmp_path, monkeypatch):
    real = tr._save
    monkeypatch.setattr(tr, "_save", lambda o, p: (real(o, p), (_ for _ in ()).throw(KeyboardInterrupt)))
    with pytest.raises(KeyboardInterrupt):
        trained(folder, tmp_path, "cnn_bilstm")
    monkeypatch.setattr(tr, "_save", real)
    other = copy.deepcopy(FAST)
    other["training"]["lr"] = .5
    with pytest.raises(RuntimeError, match="another configuration"):
        trained(folder, tmp_path, "cnn_bilstm", other)


def test_one_cycle_schedule_covers_all_epochs(folder, tmp_path, monkeypatch):
    made, real = [], torch.optim.lr_scheduler.OneCycleLR
    monkeypatch.setattr(torch.optim.lr_scheduler, "OneCycleLR", lambda *a, **k: made.append(real(*a, **k)) or made[-1])
    trained(folder, tmp_path, "resnet")
    assert made[0].total_steps == 4 == made[0].last_epoch                        # 144 windows in batches of 128, two epochs
    assert FAST["models"]["resnet"] == RESNET


def test_networks_can_learn_and_random_labels_cannot(tmp_path):
    cfg = copy.deepcopy(FAST)
    cfg["training"].update(max_epochs=6, batch=64)
    scores = {}
    for signal in (True, False):
        make(tmp_path / f"d{signal}", 80, 40, 100, seed=3, signal=signal)
        out = tmp_path / f"o{signal}"
        f = trained(tmp_path / f"d{signal}", out, "cnn_bilstm", cfg)
        evaluated(tmp_path / f"d{signal}", out, "cnn_bilstm", cfg)
        d = pd.read_csv(f / "predictions.csv")
        scores[signal] = np.mean([roc_auc_score(d[f"y_{k}"], d[f"score_{k}"]) for k in px.CLASSES])
    assert scores[True] > .85 and abs(scores[False] - .5) < .12, scores


@pytest.mark.parametrize("name", list(FAST["models"]))
def test_every_model_completes(folder, tmp_path, name):
    cfg = copy.deepcopy(FAST)
    cfg["training"]["max_epochs"] = 1
    f = trained(folder, tmp_path, name, cfg)
    assert evaluated(folder, tmp_path, name, cfg) == "ran"
    d, s = pd.read_csv(f / "predictions.csv"), json.loads((f / "selection.json").read_text())
    single = cfg["models"][name].get("task") == "single_label"
    assert len(d) == (12 if single else 20) and d.ecg_id.between(37, 56).all()    # 12 of 20 have exactly one superclass
    P = d[[f"prob_{k}" for k in px.CLASSES]].to_numpy()
    assert ((0 <= P) & (P <= 1)).all() and (not single or np.allclose(P.sum(1), 1))
    assert (f / "robustness.npz").exists() == (name in CFG["robustness"]["models"])
    assert (s["n_parameters"] is None) == (name == "lead_statistics")
    if name == "after_zscore":
        z = tr.restore(cfg["models"][name], 201, f, "cpu")
        assert z.centre.tolist() == [0, 0] and z.scale.tolist() == [1, 1]


def test_configuration_changes_one_thing_per_ablation():
    base = CFG["models"]["proposed"]
    for name in ("scales_fixed", "no_gat", "no_bilstm", *CFG["conditional_models"]):
        s = {**CFG["models"], **CFG["conditional_models"]}[name]
        changed = {k for k in s.keys() | base.keys() if s.get(k) != base.get(k)}
        assert changed == ({"lead_features"} if name == "after_zscore" else {"options"}), name
        assert name.startswith("configuration") or len(s.get("options", {"x": 0})) == 1
    assert "training" not in base and "options" not in base


# ------------------------------------------------------------ evaluation

def frame(n=300, seed=0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({"ecg_id": range(n), "patient_id": r.integers(0, 200, n)})
    for k in tr.TARGETS:
        y = r.integers(0, 2, n)
        s = (y + r.normal(size=n)).round(2)
        d[f"y_{k}"], d[f"score_{k}"], d[f"prob_{k}"] = y, s, 1 / (1 + np.exp(-s))
        for t in ev.POINTS:
            d[f"flag_{t}_{k}"] = (s > .5).astype(int)
        d[f"known_{k}"] = y
    return d


def test_metrics_match_scikit_learn_and_exclude_the_screening_view_from_the_macro_average():
    d = frame()
    m = {k: v[0] for k, v in ev.one_run(d, np.ones((1, 300))).items()}
    each = [roc_auc_score(d[f"y_{k}"], d[f"score_{k}"]) for k in px.CLASSES]
    assert m["macro_auroc"] == pytest.approx(np.mean(each)) and m["CD.auroc"] == pytest.approx(each[3])
    assert m["macro_auprc"] == pytest.approx(np.mean([average_precision_score(d[f"y_{k}"], d[f"score_{k}"]) for k in px.CLASSES]))
    assert m["MI.youden.f1"] == pytest.approx(f1_score(d.y_MI, d.flag_youden_MI))
    r = np.random.default_rng(1)
    e = pd.DataFrame({"y": r.integers(0, 5, 200), "predicted": r.integers(0, 5, 200), **{f"prob_{k}": r.random(200) for k in px.CLASSES}})
    s = {k: v[0] for k, v in ev.single_label_run(e, np.ones((1, 200))).items()}
    assert s["macro_f1"] == pytest.approx(f1_score(e.y, e.predicted, average="macro")) and s["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(e.y, e.predicted))
    C = confusion_matrix(e.y, e.predicted)
    assert all(s[f"confusion.{a}.{b}"] == C[i, j] for i, a in enumerate(px.CLASSES) for j, b in enumerate(px.CLASSES))


def test_bootstrap_draws_patients_and_stays_paired():
    d = frame()
    W = ev.patient_weights(d, 30)
    for _, w in d.assign(i=range(300)).groupby("patient_id").i:
        assert (W[:, w] == W[:, w.iloc[:1]]).all()
    literal = pd.concat([d.iloc[[i]] for i in np.repeat(np.arange(300), W[0].astype(int))])
    assert ev.one_run(d, W[:1])["MI.auroc"][0] == pytest.approx(roc_auc_score(literal.y_MI, literal.score_MI))
    seeds, boot = ev.evaluate({1: d, 2: d}, ev.one_run, 40)
    t = ev.compare({"a": seeds, "b": seeds}, {"a": boot, "b": boot}, {"primary_comparison": ["a", "b"], "secondary_comparisons": [], "exploratory_comparisons": []})
    assert t.difference[0] == 0 == t.ci_low[0] == t.ci_high[0] and t.decision[0] == "no difference established"


def test_decision_rule_and_variation_between_seeds():
    r = np.random.default_rng(0)
    plan = {"primary_comparison": ["a", "b"], "secondary_comparisons": [["a", "c"], ["a", "d"]], "exploratory_comparisons": [["b", "c"]]}
    boot = {k: {"macro_auroc": m + .002 * r.normal(size=500)} for k, m in zip("abcd", (.90, .85, .85, .90))}
    steady = {k: {"macro_auroc": np.full(5, m)} for k, m in zip("abcd", (.90, .85, .85, .90))}
    t = ev.compare(steady, boot, plan)
    assert t.decision.tolist() == ["difference supported", "difference supported", "no difference established", "exploratory, none"]
    assert t.p_adjusted[1] == pytest.approx(min(1, 2 * t.p[1])) and np.isnan(t.p_adjusted[3])
    noisy = {**steady, "a": {"macro_auroc": .90 + np.array([-.06, -.03, 0, .03, .06])}}
    assert ev.compare(noisy, boot, plan).decision[0] == "no difference established"


def test_subsets_by_hand():
    d = frame()
    t = ev.subsets({"m": {1: d}}).set_index("subset")
    n = d[[f"y_{k}" for k in px.CLASSES]].sum(axis=1)
    assert t.recordings["exactly one superclass (used by the five-class task)"] == (n == 1).sum() and t.recordings["not used by the five-class task"] == (n != 1).sum()
    u = d[n > 0]
    assert t.value["at least one target superclass"] == pytest.approx(np.mean([roc_auc_score(u[f"y_{k}"], u[f"score_{k}"]) for k in px.CLASSES]))
    assert t.value["no recorded target superclass: mean probability of NORM"] == pytest.approx(d.prob_NORM[n == 0].mean())


# ------------------------------------------------------------ command line

def test_official_data_cannot_be_trained_on_before_the_freeze(folder, tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/run_ptbxl.py"), "train", "--data", str(folder), "--out", str(tmp_path / "o")], capture_output=True, text=True)
    assert r.returncode and "the protocol is not frozen" in r.stderr and not (tmp_path / "o").exists()


def test_pipeline_end_to_end(folder, tmp_path):
    cfg = copy.deepcopy(FAST)
    cfg["training"]["max_epochs"] = 1
    cfg["evaluation"].update(seeds=[201, 202], primary_comparison=["cnn_bilstm", "lead_statistics"], secondary_comparisons=[["cnn_bilstm", "transformer"]])
    cfg["models"] = {k: cfg["models"][k] for k in ("lead_statistics", "cnn_bilstm", "transformer")} | {
        "five_class": {"network": "conv_bilstm", "task": "single_label"}}
    cfg["robustness"]["models"] = ["cnn_bilstm"]
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    out = tmp_path / "o"
    cli = lambda *a: subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts/run_ptbxl.py"), *a, "--data", str(folder), "--out", str(out),
                                     "--config", str(tmp_path / "c.yaml"), "--device", "cpu"], capture_output=True, text=True)
    r = cli("train", "--seeds", "201")
    assert r.returncode == 0, r.stderr
    assert not list(out.rglob("predictions.csv"))
    lock = str(lock_for(cfg, tmp_path))
    r = cli("test", "--lock", lock)
    assert r.returncode and "model selection is unfinished" in r.stderr and not list(out.rglob("predictions.csv"))
    r = cli("train")
    assert r.returncode == 0 and r.stdout.count("skipped") == 4 and r.stdout.count(" ran\n") == 4, r.stderr
    r = cli("test", "--lock", lock)
    assert r.returncode == 0, r.stderr
    assert "NOT PTB-XL" in r.stdout
    t = pd.read_csv(out / "tables/metrics.csv").set_index(["model", "metric"]).estimate
    assert t["five_class", "accuracy"] == pytest.approx(sum(t["five_class", f"confusion.{k}.{k}"] for k in px.CLASSES) / 12)
    assert sum(t["cnn_bilstm", f"MI.youden.{k}"] for k in ("tp", "fp", "fn", "tn")) == pytest.approx(20)
    c = pd.read_csv(out / "tables/comparisons.csv")
    assert c.role.tolist() == ["primary", "secondary"]
    b = pd.read_csv(out / "tables/robustness.csv").set_index("test_inputs").macro_auroc
    assert len(b) == 6 and b["unchanged"] == pytest.approx(t["cnn_bilstm", "macro_auroc"])


def test_a_failed_run_is_recorded_and_not_replaced(folder, tmp_path, monkeypatch):
    import run_ptbxl
    cfg = copy.deepcopy(FAST)
    cfg["models"] = {"cnn_bilstm": cfg["models"]["cnn_bilstm"] | {"training": {"lr": float("inf")}}, "lead_statistics": cfg["models"]["lead_statistics"]}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["x", "train", "--data", str(folder), "--out", str(tmp_path / "o"), "--config", str(tmp_path / "c.yaml"), "--device", "cpu"])
    with pytest.raises(SystemExit) as e:
        run_ptbxl.main()
    f = tr.folder_of(tmp_path / "o", "cnn_bilstm", 201)
    assert e.value.code and "not finite" in json.loads((f / "failure_1.json").read_text())["error"] and not (f / "selection.json").exists()
    assert (tr.folder_of(tmp_path / "o", "lead_statistics", 201) / "selection.json").exists()
