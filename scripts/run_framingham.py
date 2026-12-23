"""Run or resume the Framingham experiment, then build its tables from the saved predictions.

    python scripts/run_framingham.py --data framingham.csv --out results/framingham
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvd.data.framingham import load  # noqa: E402
from cvd.evaluation.framingham import report  # noqa: E402
from cvd.training.framingham import run_one  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/framingham.yaml"))
    ap.add_argument("--models", nargs="+", help="default: all in the config")
    ap.add_argument("--seeds", nargs="+", type=int, help="default: all in the config")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel runs; -1 uses every CPU core")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    models, seeds = a.models or list(cfg["models"]), a.seeds or cfg["evaluation"]["seeds"]
    X, y, info = load(a.data, cfg["dataset"])
    print(json.dumps(info, indent=2))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "data_info.json").write_text(json.dumps(info, indent=2))
    # Seed by seed, so an interrupted session still leaves complete seeds behind.
    todo = [(m, s, f) for s in seeds for m in models for f in range(cfg["evaluation"]["outer_folds"])]
    t0, ran = time.time(), 0
    results = Parallel(n_jobs=a.jobs, return_as="generator")(
        delayed(run_one)(cfg, m, s, f, X, y, info, a.out) for m, s, f in todo)
    for i, ((m, s, f), state) in enumerate(zip(todo, results), 1):
        ran += state == "ran"
        if i % 10 == 0 or i == len(todo):
            print(f"{i}/{len(todo)} done, last {m} seed {s} fold {f}, {time.time() - t0:.0f}s", flush=True)
    print(f"{ran} new runs, {len(todo) - ran} already finished\n")
    report(cfg, a.out, seeds, models)
    print((out / "tables/report.md").read_text())


if __name__ == "__main__":
    main()
