"""Checks of the corrected outcome and of everything that could leak it. Artificial data only."""
import copy
import json
import sys

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from test_framingham import CFG, DS, FAST, ROOT, add_labels, artificial, cli, cohort, do_select, lock_for, read
from cvd import protocol
from cvd.data import framingham as data
from cvd.data import outcome as oc
from cvd.evaluation import framingham as ev
from cvd.training import framingham as tr

sys.path.insert(0, str(ROOT / "scripts"))
import build_corrected_outcome as builder  # noqa: E402
from build_corrected_outcome import append_columns, build  # noqa: E402
from verify_row_linkage import verify  # noqa: E402

FEATURES = data.feature_names(DS)
event = lambda *rows: pd.DataFrame(rows, columns=["ANYCHD", "TIMECHD", "DEATH", "TIMEDTH"])


def source(n=300, seed=3):
    """An artificial event file in the layout of the original study data, with three examinations per patient."""
    r = np.random.default_rng(seed)
    a = artificial(n, seed)
    b = pd.DataFrame({v: a[k].astype(float) for k, v in oc.SOURCE_NAMES.items()})
    b["SEX"] = np.where(a.male == 1, 1.0, 2.0)
    b["RANDID"], b["PREVCHD"] = np.arange(n) + 1000.0, (r.random(n) < .1).astype(float)
    b["TIMEDTH"] = r.integers(100, 8766, n).astype(float)
    b["DEATH"], b["ANYCHD"] = (r.random(n) < .4).astype(float), (r.random(n) < .3).astype(float)
    b["TIMECHD"] = np.where(b.ANYCHD == 1, np.ceil(b.TIMEDTH * r.uniform(.2, 1, n)), b.TIMEDTH)
    b.loc[b.PREVCHD == 1, ["ANYCHD", "TIMECHD"]] = [1.0, 0.0]
    return pd.concat([b.assign(PERIOD=p) for p in (1.0, 2.0, 3.0)], ignore_index=True)


def kaggle_like(s):
    """The CSV as published: predictors and the faulty label only."""
    b = s[(s.PERIOD == 1) & (s.PREVCHD == 0)].reset_index(drop=True)
    d = pd.DataFrame({k: b[v] for k, v in oc.SOURCE_NAMES.items()}).assign(male=(b.SEX == 1).astype(int))
    return d.assign(TenYearCHD=(b.TIMECHD <= 3650).astype(int)), b


# ------------------------------------------------------------ construction

def test_outcome_needs_the_event_and_the_date():
    y, s = oc.corrected(event((1, 1, 0, 8766), (1, 3650, 1, 4000), (1, 3651, 0, 8766), (0, 2000, 1, 2000),
                              (0, 2000, 0, 8766), (0, 3650, 1, 3650), (0, 3651, 1, 3651), (0, 8766, 0, 8766)))
    assert y.tolist() == [1, 1, 0, 0, 0, 0, 0, 0]
    assert s.tolist() == [oc.CHD, oc.CHD, oc.LATER, oc.DIED, oc.ENDED, oc.DIED, oc.NONE, oc.NONE]


@pytest.mark.parametrize("bad", [(np.nan, 100, 0, 100), (1, np.nan, 0, 100), (0, 100, np.nan, 100), (0, 100, 1, np.nan), (2, 100, 0, 100)])
def test_missing_or_invalid_event_fields_stop_construction(bad):
    with pytest.raises(ValueError, match="missing or invalid"):
        oc.corrected(event((1, 10, 0, 10), bad))


def test_eligibility_keeps_first_examinations_without_earlier_chd():
    s = source()
    b = oc.eligible(s)
    assert len(b) == (s[s.PERIOD == 1].PREVCHD == 0).sum() < 300 and b.RANDID.is_unique and (b.PREVCHD == 0).all()
    with pytest.raises(ValueError, match="twice"):
        oc.eligible(pd.concat([s, s[(s.PERIOD == 1) & (s.PREVCHD == 0)].head(1)]))
    s.loc[(s.PERIOD == 1) & (s.PREVCHD == 0) & (s.ANYCHD == 1), "TIMECHD"] = 0
    with pytest.raises(ValueError, match="day 0"):
        oc.eligible(s)


def test_patients_are_matched_correctly_in_any_order_and_never_guessed():
    s = source()
    ours, b = kaggle_like(s)
    order = np.random.default_rng(0).permutation(len(ours))
    assert ours.glucose.isna().any() and np.array_equal(oc.link(ours.iloc[order], b), order)
    changed, twin = ours.copy(), ours.copy()
    changed.loc[0, "age"] += 1
    twin.iloc[1] = twin.iloc[0]
    for bad in (changed, twin, ours.iloc[1:]):
        with pytest.raises(ValueError, match="one-to-one"):
            oc.link(bad, b)


@pytest.mark.parametrize("end", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("last", [True, False])
def test_every_original_character_is_kept(end, last):
    s = source()
    ours, b = kaggle_like(s)
    raw = ours.to_csv(index=False, na_rep="NA", lineterminator=end).encode()
    raw = raw if last else raw[:-len(end)]
    _, y, status, new = build(raw, s)
    old_lines, new_lines = raw.decode().split(end), new.decode().split(end)
    assert len(old_lines) == len(new_lines) and all(n.startswith(o) for o, n in zip(old_lines, new_lines))
    assert [n[len(o):] for o, n in zip(old_lines, new_lines)][1:len(y) + 1] == [f",{a},{c}" for a, c in zip(y, status)]
    assert np.array_equal(y, ((b.ANYCHD == 1) & (b.TIMECHD <= 3650)).astype(int))
    with pytest.raises(ValueError, match="layout"):
        append_columns(raw, y[1:], status[1:])


def test_undocumented_label_differences_are_refused(tmp_path):
    d = artificial()
    for column, row in (("TenYearCHD", d.index[d.CHD10_status == oc.NONE][0]), ("CHD10_corrected", d.index[d.CHD10_status == oc.DIED][0])):
        bad = d.copy()
        bad.loc[row, column] = 1 - bad.loc[row, column]
        bad.to_csv(tmp_path / "bad.csv", index=False)
        with pytest.raises(ValueError, match="not documented|contradicts"):
            data.load(tmp_path / "bad.csv", DS)
    d.assign(CHD10_status="other").to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="unknown"):
        data.load(tmp_path / "bad.csv", DS)


def test_builder_refuses_another_file_and_never_overwrites(tmp_path, monkeypatch):
    f, o = tmp_path / "d.csv", tmp_path / "o.csv"
    artificial().to_csv(f, index=False)
    before = f.read_bytes()
    run = lambda out: (monkeypatch.setattr(sys, "argv", ["build", "--data", str(f), "--events", "x.rda", "--out", str(out), "--record", str(tmp_path / "r.json")]), builder.main())
    with pytest.raises(SystemExit, match="not the approved source"):
        run(o)
    monkeypatch.setattr(builder, "SOURCE_SHA256", builder.sha(before))
    o.write_text("earlier result")
    for out in (f, o):
        with pytest.raises(SystemExit, match="never overwritten"):
            run(out)
    assert f.read_bytes() == before and o.read_text() == "earlier result" and not (tmp_path / "r.json").exists()


def test_row_linkage_check_accepts_the_right_link_and_detects_wrong_ones():
    s = source()
    ours, b = kaggle_like(s)
    y, status = oc.corrected(b)
    good = ours.assign(**{oc.CORRECTED: y, oc.STATUS: status})
    r, link = verify(ours, good, s)
    assert r["reliable"] and np.array_equal(link.RANDID, b.RANDID) and r["values"]["ambiguous (several participants fit)"] == 0

    def swap(d, columns):  # exchange two patients; every total stays the same
        i, j = np.flatnonzero(y == 1)[0], np.flatnonzero(y == 0)[0]
        d = d.copy()
        d.loc[[i, j], columns] = d.loc[[j, i], columns].to_numpy()
        return d

    r, _ = verify(ours, swap(good, [oc.CORRECTED, oc.STATUS]), s)
    assert not r["reliable"] and r["corrected_label"]["rows that differ"] == 2
    order = np.random.default_rng(0).permutation(len(ours))
    r, _ = verify(ours.iloc[order].reset_index(drop=True), good.iloc[order].reset_index(drop=True), s)
    assert not r["reliable"] and r["position"]["rows where the two methods disagree"] > 0
    twin, lost = ours.copy(), ours.copy()
    twin.iloc[1], lost.loc[0, "age"] = twin.iloc[0], 1.5
    assert not verify(twin, good, s)[0]["reliable"] and not verify(lost, good, s)[0]["reliable"]


# ------------------------------------------------------------ leakage of labels

@pytest.mark.parametrize("name", sorted(oc.AFTER_BASELINE))
def test_nothing_known_after_baseline_can_be_a_predictor(tmp_path, name):
    ds = copy.deepcopy(DS)
    ds["binary"] = ds["binary"] + [name]
    artificial().assign(**{name: 1}).to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError, match="known only after baseline"):
        data.load(tmp_path / "d.csv", ds)


def test_models_receive_only_the_15_baseline_predictors(tmp_path):
    X, y, info = cohort(tmp_path)
    assert list(X.columns) == FEATURES and len(FEATURES) == 15 and np.array_equal(y, artificial().CHD10_corrected)
    p = data.Preprocessor(DS).fit(X)
    assert p.transform(X).shape[1] == 15 and p.similarity_space(X, "euclidean")[0].shape[1] == 15
    assert int(X.glucose.isna().sum()) == info["missing"]["glucose"] == 60


@pytest.mark.parametrize("name", ["logreg_smote", "scalar_gate"])
def test_original_label_and_status_never_reach_a_model(tmp_path, name):
    """Same predictors and outcome, very different original labels and reasons: nothing learned may change."""
    d, r, got = artificial(), np.random.default_rng(9), []
    other = add_labels(d, d.CHD10_corrected.to_numpy(), r)
    assert (other.TenYearCHD != d.TenYearCHD).sum() > 20
    for k, v in (("a", d), ("b", other)):
        (tmp_path / k).mkdir()
        v.to_csv(tmp_path / k / "d.csv", index=False)
        X, y, info = data.load(tmp_path / k / "d.csv", DS)
        do_select(FAST, name, X, y, info, tmp_path / k)
        tr.freeze_selections(tmp_path / k, [(name, 101, 0)])
        tr.run_test(FAST, name, 101, 0, X, y, info, tmp_path / k, lock_for(FAST, tmp_path))
        s = read(tmp_path / k, name)
        got.append(([s[c] for c in ("chosen", "epochs", "calibration", "thresholds", "candidates")], read(tmp_path / k, name, "predictions.csv")))
    assert got[0][0] == got[1][0]
    pd.testing.assert_frame_equal(got[0][1].drop(columns="status"), got[1][1].drop(columns="status"))


def test_superseded_label_cannot_be_approved_or_tested(tmp_path):
    old = yaml.safe_load(open(ROOT / "configs/framingham.yaml"))
    with pytest.raises(PermissionError, match="not a CHD outcome"):
        protocol.freeze(old, "someone", tmp_path / "l.json")
    (tmp_path / "l.json").write_text(json.dumps({"config_sha256": protocol.sha(old), "code_sha256": protocol.code_hash()}))
    with pytest.raises(PermissionError, match="not a CHD outcome"):
        protocol.require_frozen(old, tmp_path / "l.json")


def test_only_the_dataset_section_differs_from_the_approved_design():
    old = yaml.safe_load(open(ROOT / "configs/framingham.yaml"))
    assert {k: v for k, v in CFG.items() if k != "dataset"} == {k: v for k, v in old.items() if k != "dataset"}
    for k in ("binary", "ordinal", "continuous"):
        assert CFG["dataset"][k] == old["dataset"][k]
    assert CFG["dataset"]["expected"]["missing"] == old["dataset"]["expected"]["missing"]


# ------------------------------------------------------------ the lower event rate

def rare(n=1200):
    d = artificial(n, 5)
    y = d.CHD10_corrected.to_numpy().copy()
    r = np.random.default_rng(1)
    y[r.choice(np.flatnonzero(y), int(y.sum() - round(.0894 * n)), False)] = 0
    return add_labels(d, y, r)


def test_folds_stay_balanced_and_separate_at_the_real_event_rate():
    y = np.zeros(4240, int)
    y[np.random.default_rng(0).choice(4240, 379, False)] = 1
    for seed in CFG["evaluation"]["seeds"]:
        for f in range(5):
            a, b = data.outer_split(y, seed, f, 5)
            assert y[b].sum() in (75, 76) and not set(a) & set(b)
            for t, v in StratifiedKFold(5, shuffle=True, random_state=seed * 100 + f).split(a, y[a]):
                assert 60 <= y[a][v].sum() <= 61 and not set(t) & set(v)


@pytest.mark.parametrize("name", ["logreg", "logreg_smote", "grad_boosting", "scalar_gate"])
def test_pipeline_is_calibrated_at_the_real_event_rate(tmp_path, name):
    """Class weights and SMOTE inflate raw risk about tenfold in odds; calibration from inner folds must undo it."""
    rare().to_csv(tmp_path / "d.csv", index=False)
    X, y, info = data.load(tmp_path / "d.csv", DS)
    assert abs(y.mean() - .0894) < .001
    do_select(FAST, name, X, y, info, tmp_path)
    tr.freeze_selections(tmp_path, [(name, 101, 0)])
    tr.run_test(FAST, name, 101, 0, X, y, info, tmp_path, lock_for(FAST, tmp_path))
    inner, p = read(tmp_path, name, "inner_predictions.csv"), read(tmp_path, name, "predictions.csv")
    assert abs(inner.prob.mean() - y.mean()) < .005 and abs(p.prob.mean() - y.mean()) < .03


def test_sensitivity_analyses_and_report_match_direct_calculations(tmp_path):
    rare().to_csv(tmp_path / "d.csv", index=False)
    cfg = copy.deepcopy(FAST)
    cfg["models"] = {"logreg": cfg["models"]["logreg"], "gat": cfg["models"]["gat"]}
    r = cli(tmp_path, cfg, "final", "--out", str(tmp_path / "o"), "--lock", str(lock_for(cfg, tmp_path)))
    assert r.returncode == 0, r.stderr
    t = pd.read_csv(tmp_path / "o/tables/robustness.csv").set_index(["model", "test_inputs"]).auroc
    runs = [read(tmp_path / "o", "logreg", "predictions.csv", fold=f) for f in range(5)]
    for k, drop in {"unchanged": [], "without_patients_of_unknown_10y_status": [oc.ENDED],
                    "without_early_deaths_and_unknown_status": [oc.DIED, oc.ENDED]}.items():
        want = np.mean([roc_auc_score(d.y_true[~d.status.isin(drop)], d.score[~d.status.isin(drop)]) for d in runs])
        assert np.isclose(t["logreg", k], want), k
    d = pd.concat(runs)
    assert np.array_equal(d.y_true == 1, d.status == oc.CHD)
    q = d.y_true.mean()
    assert f"Event rate {100 * q:.1f}%" in r.stdout and f"AUPRC {q:.3f}" in r.stdout and f"score {q * (1 - q):.3f}" in r.stdout
    assert "status" not in json.loads((tmp_path / "o/stage.json").read_text())["data"] and oc.DIED not in r.stdout
    assert ev.STATUS_CHECKS.keys() <= set(t["gat"].index)
