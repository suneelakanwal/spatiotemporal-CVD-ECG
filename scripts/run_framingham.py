"""Framingham experiment with the corrected outcome (scripts/build_corrected_outcome.py). Finished work is skipped when a command is repeated.

    python scripts/run_framingham.py pilot --data framingham_corrected.csv --out results/framingham_corrected_pilot
    python scripts/run_framingham.py final --data framingham_corrected.csv --out results/framingham_corrected --lock configs/framingham_corrected.lock.json

pilot  inner cross-validation only; outer test folds are never scored
final  needs a frozen protocol; completes ALL model selection before scoring any test fold
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd import protocol  # noqa: E402
from cvd.data.framingham import load, outer_split  # noqa: E402
from cvd.evaluation.framingham import pilot_report, report  # noqa: E402
from cvd.training.framingham import GRAPH_MODEL, freeze_selections, run_test, select, write_json  # noqa: E402


def run_all(tasks, jobs, label):
    t0, states = time.time(), []
    for i, s in enumerate(Parallel(jobs, return_as="generator")(tasks), 1):
        states.append(s)
        if i % 10 == 0 or i == len(tasks):
            print(f"{label}: {i}/{len(tasks)}, {time.time() - t0:.0f}s", flush=True)
    print(f"{label}: {states.count('ran')} ran, {states.count('skipped')} already finished", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["pilot", "final"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lock")
    ap.add_argument("--config", default=str(ROOT / "configs/framingham_corrected.yaml"))
    ap.add_argument("--conditional", nargs="*", default=[], help="lower-priority models to add; the lock file must cover them")
    ap.add_argument("--censoring-weights", help="private CSV with one column `weight`, in the order of the analysed patients")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel runs; -1 uses every CPU core")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for m in a.conditional:
        cfg["models"][m] = cfg["conditional_models"][m]
    if a.stage == "final":
        protocol.require_frozen(cfg, a.lock)
    X, y, info = load(a.data, cfg["dataset"])
    public = {k: v for k, v in info.items() if k not in ("status", "unknown_outcome")}
    weights = None if a.censoring_weights is None else pd.read_csv(a.censoring_weights).weight.to_numpy()
    if weights is not None and (len(weights) != len(y) or not (weights >= 0).all()):
        raise SystemExit("the censoring weights do not belong to these patients")
    print(json.dumps(public))
    ev, out = cfg["evaluation"], Path(a.out)
    plan = cfg["pilot"] if a.stage == "pilot" else {
        "models": list(cfg["models"]), "seeds": ev["seeds"], "folds": list(range(ev["outer_folds"]))}
    out.mkdir(parents=True, exist_ok=True)
    if (out / "stage.json").exists() and json.loads((out / "stage.json").read_text())["stage"] != a.stage:
        raise SystemExit("pilot and final runs need separate output folders")
    write_json(out / "stage.json", {"stage": a.stage, "config_sha256": protocol.sha(cfg), "data": public})
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    jobs = [(m, s, f) for s in plan["seeds"] for f in plan["folds"] for m in plan["models"]]

    def selection(m, s, f):
        train, _ = outer_split(y, s, f, ev["outer_folds"])
        return delayed(select)(cfg, m, s, f, X.iloc[train], y[train], info["sha256"], a.out)  # test rows are not passed

    # The graph is chosen first because the fusion models reuse it.
    run_all([selection(*j) for j in jobs if j[0] == GRAPH_MODEL], a.jobs, "graph selection")
    run_all([selection(*j) for j in jobs if j[0] != GRAPH_MODEL], a.jobs, "model selection")
    if a.stage == "pilot":
        print(pilot_report(cfg, out, plan["models"], plan["seeds"], plan["folds"]).round(4).to_string(index=False))
        return
    freeze_selections(out, jobs)
    run_all([delayed(run_test)(cfg, *j, X, y, info, a.out, a.lock) for j in jobs], a.jobs, "test folds")
    report(cfg, out, plan["models"], plan["seeds"], weights)
    print((out / "tables/report.md").read_text())


if __name__ == "__main__":
    main()
