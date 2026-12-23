"""Gate 3: repeat one pilot selection in its own process, with every data access recorded.

    python scripts/gate3_diagnose.py --data D --out NEW_FOLDER --compare PILOT_FOLDER --model gat --fold 0

Runs the unmodified select() from the verified code and wraps it only to observe. Any attempt to use the
test-scoring code, or to fit on a patient outside the inner-training rows, stops the run. The result is
compared with the pilot. Patient identifiers and predictions stay in the private folders.
"""
import argparse
import hashlib
import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

ap = argparse.ArgumentParser()
for k in ("data", "out", "compare", "model"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--seed", type=int, default=101)
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--code", default=str(Path(__file__).resolve().parents[1]), help="checkout holding the verified code")
a = ap.parse_args()
sys.path.insert(0, a.code)
from cvd import protocol  # noqa: E402
from cvd.data import framingham as data  # noqa: E402
from cvd.training import framingham as T  # noqa: E402

cfg = yaml.safe_load(open(Path(a.code) / "configs/framingham.yaml"))
X, y, info = data.load(a.data, cfg["dataset"])
ev, base = cfg["evaluation"], a.seed * 100 + a.fold
train, test = data.outer_split(y, a.seed, a.fold, ev["outer_folds"])
outer_test = set(test.tolist())
inner = [(set(train[p].tolist()), set(train[q].tolist())) for p, q in
         StratifiedKFold(ev["inner_folds"], shuffle=True, random_state=base).split(np.zeros(len(train)), y[train])]
n_candidates = len(T.candidates(cfg["models"][a.model]))
seen = {"preprocessing_fits": 0, "rows_transformed": set(), "model_fits": 0, "score_calls": 0}
problems, iterations, gates, opened = [], [], [], []


def forbid(name):
    def stop(*_, **__):
        raise SystemExit(f"FORBIDDEN: {name} was called during the pilot")
    return stop


T.run_test, T.freeze_selections, protocol.require_frozen, data.perturbations = map(
    forbid, ("run_test", "freeze_selections", "require_frozen", "perturbations"))
fit0, impute0 = data.Preprocessor.fit, data.Preprocessor.impute


def fit(self, F):
    ids, i = set(F.index.tolist()), seen["preprocessing_fits"] % ev["inner_folds"]
    if ids != inner[i][0] or ids & inner[i][1] or ids & outer_test:
        raise SystemExit("preprocessing was fitted on the wrong patients")
    seen["preprocessing_fits"] += 1
    return fit0(self, F)


def impute(self, F):
    ids = set(F.index.tolist())
    if ids & outer_test:
        raise SystemExit("an outer-test patient reached the transform")
    seen["rows_transformed"] |= ids
    return impute0(self, F)


data.Preprocessor.fit, data.Preprocessor.impute = fit, impute
make0 = T.make_model


def make(*args):
    m = make0(*args)
    f0, s0 = m.fit, m.score

    def model_fit(Z, labels, *r, **k):
        i = seen["model_fits"] % ev["inner_folds"]
        want = np.array(sorted(inner[i][0]))
        # The outcomes handed to the model must be exactly those of the inner-training patients.
        if not np.array_equal(labels, y[want]) or len(Z) != len(want):
            raise SystemExit("a model was fitted on the wrong patients")
        seen["model_fits"] += 1
        out = f0(Z, labels, *r, **k)
        if hasattr(m, "model") and hasattr(m.model, "n_iter_") and args[1].startswith("logreg"):
            iterations.append(int(np.max(m.model.n_iter_)))
        return out

    def model_score(*r, **k):
        seen["score_calls"] += 1
        s, w = s0(*r, **k)
        if not np.isfinite(s).all():
            problems.append("non-finite score")
        if s.std() < 1e-3:
            problems.append("nearly constant scores")
        if w is not None and args[1].startswith("scalar_gate"):
            w = w.reshape(len(w), -1)[:, 0]  # weight of the graph; the patient's own features get the rest
            gates.append((float(np.mean(w)), float(np.std(w)), float(np.mean((w < .01) | (w > .99)))))
        return s, w

    m.fit, m.score = model_fit, model_score
    return m


T.make_model = make
data_path = str(Path(a.data).resolve())
sys.addaudithook(lambda e, v: opened.append((str(v[0]), str(v[1]))) if e == "open" and isinstance(v[0], (str, Path)) else None)

folder, other = T.run_dir(a.out, a.model, a.seed, a.fold), T.run_dir(a.compare, a.model, a.seed, a.fold)
t0 = time.time()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    T.select(cfg, a.model, a.seed, a.fold, X.iloc[train], y[train], info["sha256"], a.out)
seconds = time.time() - t0
if seen["rows_transformed"] != set(train.tolist()):
    raise SystemExit("the transformed patients are not exactly the outer-training patients")

new, old = (json.loads((f / "selection.json").read_text()) for f in (folder, other))
same = lambda k: new[k] == old[k]
digest = lambda f: hashlib.sha256((f / "inner_predictions.csv").read_bytes()).hexdigest()
pred = pd.read_csv(folder / "inner_predictions.csv")
hist = pd.read_csv(folder / "inner_history.csv") if (folder / "inner_history.csv").exists() else None
grid, chosen = cfg["models"][a.model]["grid"], new["chosen"]
last = hist.groupby(["candidate", "inner_fold"]).epoch.max() if hist is not None else None
thr = new["thresholds"]
pos, neg = pred[pred.y_true == 1].prob, pred[pred.y_true == 0].prob
touched = sorted({p for p, m in opened if str(Path(a.out).resolve()) in str(Path(p).resolve())} | {p for p, m in opened if "predictions" in p})
row = {
    "model": a.model, "seed": a.seed, "outer_fold": a.fold, "finished": True, "candidates": n_candidates, "inner_fits": seen["model_fits"],
    "preprocessing_fits": seen["preprocessing_fits"], "score_calls_on_inner_validation": seen["score_calls"],
    "outer_test_patients_used": len(seen["rows_transformed"] & outer_test) + len(set(pred.row_id) & outer_test),
    "chosen": json.dumps(chosen), "chosen_at_grid_edge": [k for k, v in grid.items() if len(v) > 2 and chosen[k] in (min(v), max(v)) and not isinstance(v[0], str)],
    "refit_epochs": new["epochs"], "fits_reaching_epoch_limit": None if last is None else int((last >= cfg["network"]["max_epochs"]).sum()),
    "logistic_iterations_max": max(iterations) if iterations else None,
    "gate_graph_weight_mean": None if not gates else float(np.mean([g[0] for g in gates])), "gate_sd_between_patients": None if not gates else float(np.mean([g[1] for g in gates])),
    "gate_share_saturated": None if not gates else float(np.mean([g[2] for g in gates])),
    "calibration_slope": new["calibration"]["slope"], "calibration_intercept": new["calibration"]["intercept"],
    "calibrated_mean_minus_event_rate": float(pred.prob.mean() - pred.y_true.mean()),
    "threshold_order_valid": thr["sensitivity_target"] <= thr["specificity_target"],
    "inner_sensitivity_at_80_target": float((pos >= thr["sensitivity_target"]).mean()),
    "inner_specificity_at_80_target": float((neg < thr["specificity_target"]).mean()),
    "problems": sorted(set(problems)), "warnings": sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in caught}),
    "same_choice_as_pilot": same("chosen") and same("epochs"), "same_calibration_and_thresholds": same("calibration") and same("thresholds"),
    "same_candidate_scores": same("candidates"), "identical_prediction_file": digest(folder) == digest(other),
    "pilot_code_commit": old["environment"]["git_commit"], "pilot_code_sha256": old["environment"]["code_sha256"], "config_sha256": protocol.sha(cfg),
    "pilot_seconds": old["seconds"], "repeat_seconds": round(seconds, 1), "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    "files_touched": sorted({Path(p).name.replace(".tmp", "") for p in touched}), "data_file_reopened_during_selection": any(str(Path(p).resolve()) == data_path for p, _ in opened if p.endswith(".csv")),
}
T.write_json(Path(a.out) / f"diagnosis_{a.model}_{a.fold}.json", row)
print(a.model, a.fold, "ok", flush=True)
