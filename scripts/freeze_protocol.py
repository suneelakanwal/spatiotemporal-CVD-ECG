"""Record approval of the final protocol. Run once, after the pilot has been reviewed.

    python scripts/freeze_protocol.py --approved-by "Name" --lock configs/framingham_corrected.lock.json
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd.protocol import freeze  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--approved-by", required=True)
ap.add_argument("--lock", required=True)
ap.add_argument("--config", default=str(ROOT / "configs/framingham_corrected.yaml"))
ap.add_argument("--conditional", nargs="*", default=[], help="lower-priority models to include")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
for m in a.conditional:
    cfg["models"][m] = cfg["conditional_models"][m]
print(freeze(cfg, a.approved_by, a.lock))
