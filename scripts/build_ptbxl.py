"""Check the official PTB-XL 1.0.3 archive file by file and store the 100 Hz signals as one array. Trains nothing.

    python scripts/build_ptbxl.py ptb-xl-...-1.0.3.zip /folder/outside/the/repository

Every .dat and .hea file is compared with the published SHA-256 list, and each header's first value and checksum per
lead with the signal. The archive itself is only read.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd.data import ptbxl  # noqa: E402

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def read_record(dat, hea):
    """Signal in units of 0.001 mV, after checking the header."""
    line = hea.decode().split("\n")
    if line[0].split()[1:4] != ["12", "100", "1000"]:
        raise ValueError(f"not 12 leads, 100 Hz, 10 s: {line[0]}")
    x = np.frombuffer(dat, "<i2").reshape(1000, 12)
    for k, f in enumerate(l.split() for l in line[1:13]):
        if f[1:3] != ["16", "1000.0(0)/mV"] or f[-1] != LEADS[k] or int(f[5]) != x[0, k] or (int(f[6]) - int(x[:, k].sum())) % 65536:
            raise ValueError(f"header and signal disagree: {line[0]} {f}")
    return x


def main(archive, out):
    out = Path(out).resolve()
    if ROOT in [out, *out.parents]:
        sys.exit("choose a folder outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(archive)
    root = z.namelist()[0].split("/")[0]
    listed = dict(reversed(l.split()) for l in z.read(f"{root}/SHA256SUMS.txt").decode().splitlines() if l.strip())

    def get(name):
        b = z.read(f"{root}/{name}")
        if hashlib.sha256(b).hexdigest() != listed[name]:
            raise ValueError(f"checksum differs: {name}")
        return b
    for t in ptbxl.SHA256:
        (out / t).write_bytes(get(t))
    db, mapping = ptbxl.tables(out)
    X = np.lib.format.open_memmap(out / "signals_100hz.npy", mode="w+", dtype="<i2", shape=(len(db), 1000, 12))
    for i, f in enumerate(db.filename_lr):
        X[i] = read_record(get(f + ".dat"), get(f + ".hea"))
    X.flush()
    Y, parts = ptbxl.superclasses(db, mapping), ptbxl.split(db)
    one, usable = ptbxl.single_label(Y), np.concatenate([ptbxl.usable_windows(ptbxl.windows(X[i:i + 2000] / 1000)) for i in range(0, len(X), 2000)])
    count = lambda v: dict(zip(ptbxl.CLASSES, map(int, v)))
    report = {"version": "1.0.3", "recordings": len(db), "patients": int(db.patient_id.nunique()), "signal_files_checked": 2 * len(db),
              "windows_per_recording": usable.shape[1], "split": {k: {
                  "recordings": len(i), "patients": int(db.patient_id.iloc[i].nunique()), "multi_label": count(Y[i].sum(0)), "no_superclass": int((Y[i].sum(1) == 0).sum()),
                  "exactly_one": count(np.bincount(one[i][one[i] >= 0], minlength=5)), "normal_only": int(ptbxl.normal(Y)[i].sum()),
                  "windows": int(usable[i].size), "windows_outside_limits": int((~usable[i]).sum())} for k, i in parts.items()}}
    (out / "dataset_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
