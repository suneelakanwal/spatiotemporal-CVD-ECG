"""Unknown outcomes, censoring weights, robust scaling and the training-only patient graph. Artificial data only."""
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from test_corrected_outcome import event, source
from test_framingham import DS, ROOT, artificial
from cvd.data import framingham as data
from cvd.data import outcome as oc
from cvd.graphs.patients import patient_edges
from cvd.models.gat_bilstm import FraminghamNet


@pytest.fixture
def labelled(tmp_path):
    b = oc.eligible(source(400, 5))
    y, s = oc.corrected(b)
    d = pd.DataFrame({k: b[v] for k, v in oc.SOURCE_NAMES.items()}).assign(male=(b.SEX == 1).astype(int))
    d["TenYearCHD"], d["CHD10_corrected"], d["CHD10_status"] = (b.TIMECHD <= 3650).astype(int), y, s
    d.to_csv(tmp_path / "d.csv", index=False)
    ds = {**{k: DS[k] for k in ("binary", "ordinal", "continuous")}, "target": "CHD10_corrected", "original_label": "TenYearCHD", "status": "CHD10_status"}
    return tmp_path / "d.csv", ds, d


def test_unknown_outcomes_are_neither_event_nor_non_event(labelled):
    path, ds, d = labelled
    unknown = d.CHD10_status == oc.ENDED
    assert unknown.sum() > 5
    X, y, info = data.load(path, {**ds, "unknown_outcome": "exclude"})
    assert len(X) == len(y) == (~unknown).sum() and oc.ENDED not in info["status"] and y.sum() == d.CHD10_corrected.sum()
    assert len(info["unknown_outcome"]) == unknown.sum() and list(info["unknown_outcome"]) == list(X)   # predictors only, no label
    assert X.index.tolist() == list(range(len(X)))
    assert len(data.load(path, ds)[0]) == len(d)                                                        # earlier configurations are unchanged


def test_manuscript_config_uses_the_exclusion():
    c = yaml.safe_load(open(ROOT / "configs/framingham_manuscript.yaml"))
    assert c["dataset"]["unknown_outcome"] == "exclude" and c["dataset"]["target"] == "CHD10_corrected"
    assert c["manuscript"] == {"k": 5, "lr": .001, "batch": 32, "max_epochs": 20, "patience": 10, "loss": "focal_bce"}
    p = c["models"]["proposed"]
    assert (p["imputation"], p["scaling"], p["imbalance"], p["grid"]) == ("iterative", "robust", "smote", {"dropout": [.3], "weight_decay": [.0001]})
    assert "options" not in p and c["models"]["proposed_tuned"]["grid"] == c["models"]["mlp"]["grid"]


def test_censoring_weights_by_hand():
    # one event, one death, one early end among the three left, then two with full follow-up
    e = event((1, 100, 0, 9000), (0, 200, 1, 200), (0, 300, 0, 9000), (0, 9000, 0, 9000), (1, 5000, 0, 9000))
    np.testing.assert_allclose(oc.censoring_weights(e), [1, 1, 0, 1.5, 1.5])


def test_censoring_weights_recover_the_true_rate():
    r = np.random.default_rng(1)
    n = 200_000
    chd, death, stop = r.exponential(12000, n), r.exponential(15000, n), r.exponential(9000, n)
    first = np.minimum.reduce([chd, death, stop, np.full(n, 8766.)])
    t = np.ceil(first)
    e = pd.DataFrame({"ANYCHD": (first == chd) * 1., "TIMECHD": t, "DEATH": (first == death) * 1., "TIMEDTH": np.where(first == stop, 9000., t)})
    truth = np.mean((chd <= 3650) & (chd < death))
    w, (y, s) = oc.censoring_weights(e), oc.corrected(e)
    assert w.sum() == pytest.approx(n) and (w[s == oc.DIED] > 0).all() and (w[s == oc.ENDED] == 0).all()
    assert abs(np.average(y, weights=w) - truth) < .003
    assert y.mean() < truth - .02                                              # counting them as "no CHD" is biased


def test_robust_scaling_uses_training_median_and_iqr():
    d = artificial(300, 2)[data.feature_names(DS)].astype(float)
    p = data.Preprocessor(DS, "iterative", "robust").fit(d.iloc[:200])
    F = p.impute(d.iloc[:200])
    Z = p.transform(d.iloc[:200])
    np.testing.assert_allclose(np.median(Z, 0), 0, atol=1e-12)
    j = list(F).index("sysBP")
    assert np.subtract(*np.percentile(Z[:, j], [75, 25])) == pytest.approx(1)
    held = d.iloc[200:].assign(sysBP=d.sysBP.iloc[200:] + 50)                  # held-out rows from a different population
    centre, width = F.median(), (F.quantile(.75) - F.quantile(.25)).replace(0, 1)
    np.testing.assert_allclose(p.transform(held), (p.impute(held) - centre) / width)


def test_only_real_training_patients_send_messages():
    r = np.random.default_rng(0)
    train, readers = r.normal(size=(60, 15)), r.normal(size=(25, 15))
    e, w = patient_edges(train, readers)
    assert e[0].max() < 60 and (e[0] != e[1]).all() and len({*map(tuple, e.T)}) == e.shape[1]
    inside = {tuple(p) for p in e.T if p[1] < 60}
    assert inside == {(j, i) for i, j in inside}                               # symmetric among training patients
    assert (np.bincount(e[1], minlength=85)[:60] >= 5).all() and (np.bincount(e[1], minlength=85)[60:] == 5).all()
    assert ((0 < w) & (w <= 1)).all()
    for i in range(60, 85):                                                    # really the nearest
        assert set(e[0][e[1] == i]) == set(np.argsort(np.linalg.norm(train - readers[i - 60], axis=1))[:5])


def test_held_out_patients_cannot_change_anyone_elses_prediction():
    r = np.random.default_rng(3)
    train, a, b = r.normal(size=(60, 15)), r.normal(size=(1, 15)), r.normal(size=(9, 15))
    m = FraminghamNet().double().eval()

    def predict(readers, rows):
        e, _ = patient_edges(train, readers)
        return m(torch.tensor(np.vstack([train, readers])), torch.tensor(e), torch.tensor(rows))[0]
    torch.testing.assert_close(predict(a, [*range(61)]), predict(np.vstack([a, b]), [*range(61)]))
