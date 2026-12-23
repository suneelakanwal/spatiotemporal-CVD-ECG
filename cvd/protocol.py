"""Freezing the protocol. Test folds of any data set can only be scored against a matching lock file."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from cvd.data.outcome import ORIGINAL

ROOT = Path(__file__).resolve().parents[1]


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def code_hash():
    h = hashlib.sha256()
    for p in sorted((ROOT / "cvd").rglob("*.py")):
        h.update(str(p.relative_to(ROOT)).encode() + p.read_bytes())
    return h.hexdigest()


def git_commit():
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() or None


def refuse_superseded_label(cfg):
    if cfg["dataset"]["target"] == ORIGINAL:
        raise PermissionError(f"{ORIGINAL} is not a CHD outcome (reports/label_audit); use the corrected outcome")


def freeze(cfg, approved_by, path):
    refuse_superseded_label(cfg)
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists. A changed protocol needs a new, documented lock file.")
    lock = {"config_sha256": sha(cfg), "code_sha256": code_hash(), "git_commit": git_commit(),
            "approved_by": approved_by, "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.write_text(json.dumps(lock, indent=2))
    return lock


def require_frozen(cfg, path):
    refuse_superseded_label(cfg)
    if path is None or not Path(path).exists():
        raise PermissionError("the protocol is not frozen: outer test folds cannot be scored")
    lock = json.loads(Path(path).read_text())
    for name, now in (("config_sha256", sha(cfg)), ("code_sha256", code_hash())):
        if lock[name] != now:
            raise PermissionError(f"{name} has changed since the protocol was frozen")
    return lock
