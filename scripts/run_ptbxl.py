"""PTB-XL experiment. Every command can be repeated: finished runs are skipped, interrupted ones continue at the last epoch.

    python scripts/run_ptbxl.py train --data DATA --out OUT --lock LOCK [--models ...] [--seeds ...]
    python scripts/run_ptbxl.py test  --data DATA --out OUT --lock LOCK      after ALL training runs; scores fold 10 once

DATA is the folder written by scripts/build_ptbxl.py. Two `train` commands may run at the same time with different models or seeds.
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd import protocol  # noqa: E402
from cvd.evaluation.ptbxl import report  # noqa: E402
from cvd.training import ptbxl as tr  # noqa: E402
from cvd.training.framingham import freeze_selections, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["train", "test"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lock", help="from scripts/freeze_protocol.py; required for the official data and for the test stage")
    ap.add_argument("--config", default=str(ROOT / "configs/ptbxl_manuscript.yaml"))
    ap.add_argument("--conditional", nargs="*", default=[], help="lower-priority models to add; the lock file must cover them")
    ap.add_argument("--models", nargs="*", help="train only these")
    ap.add_argument("--seeds", nargs="*", type=int, help="train only these")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for m in a.conditional:
        cfg["models"][m] = cfg["conditional_models"][m]
    if a.stage == "test" or cfg["dataset"]["verify"]:                    # real data are never trained on before the protocol is frozen
        protocol.require_frozen(cfg, a.lock)
    out, jobs = Path(a.out), [(m, s) for s in cfg["evaluation"]["seeds"] for m in cfg["models"]]
    if ROOT in [out.resolve(), *out.resolve().parents]:
        sys.exit("choose an output folder outside the repository: predictions are patient-level data")
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "train":
        chosen = [(m, s) for m, s in jobs if m in (a.models or cfg["models"]) and s in (a.seeds or cfg["evaluation"]["seeds"])]
        data, sha = tr.load(a.data, cfg, ["train", "validation"], a.device)
        failed = 0
        for m, s in chosen:
            try:
                print(m, s, tr.train(cfg, m, s, data, sha, out), flush=True)
            except RuntimeError as e:                                     # recorded, never replaced by another seed
                failed += 1
                folder = tr.folder_of(out, m, s)
                write_json(folder / f"failure_{len(list(folder.glob('failure_*.json'))) + 1}.json", {"error": str(e), "trace": traceback.format_exc()})
                print(m, s, "FAILED:", e, flush=True)
        sys.exit(failed > 0)
    freeze_selections(out, [(m, s, tr.FOLD) for m, s in jobs])
    data, sha = tr.load(a.data, cfg, ["test"], a.device, a.lock)
    for m, s in jobs:
        print(m, s, tr.test(cfg, m, s, data["test"], sha, out, a.lock), flush=True)
    report(cfg, out, list(cfg["models"]))
    print((out / "tables/report.md").read_text())


if __name__ == "__main__":
    main()
