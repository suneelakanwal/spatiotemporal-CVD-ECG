"""Write a folder with ARTIFICIAL recordings in the layout of scripts/build_ptbxl.py, for tests and timing. Not PTB-XL.

    python scripts/make_artificial_ptbxl.py FOLDER --train 1000 --validation 150 --test 150
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CODES = {"NORM": "NORM", "IMI": "MI", "ISC_": "STTC", "LAFB": "CD", "LVH": "HYP"}


def make(folder, train, validation, test, seed=0, signal=True):
    """Class c adds a wave of its own frequency and amplitude to leads c and c + 5. Some patients have two recordings."""
    folder, r, n = Path(folder), np.random.default_rng(seed), train + validation + test
    folder.mkdir(parents=True, exist_ok=True)
    fold = np.r_[1 + np.arange(train) % 8, np.full(validation, 9), np.full(test, 10)]
    sets = [["NORM"], ["IMI"], ["ISC_"], ["LAFB"], ["LVH"], [], ["IMI", "ISC_"], ["LAFB", "LVH"], ["NORM", "LAFB"], ["NORM"]]
    codes = [sets[(i - s) % 10] for s, m in ((0, train), (train, validation), (train + validation, test)) for i in range(s, s + m)]
    t, X = np.arange(1000) / 100, np.zeros((n, 1000, 12))
    for i in range(n):
        X[i] = .25 * np.sin(2 * np.pi * 1.2 * t[:, None] + r.uniform(0, 6, 12)) + .05 * r.normal(size=(1000, 12))
        for c, k in enumerate(CODES):
            if signal and k in codes[i]:
                X[i][:, [c, c + 5]] += (.5 + .2 * c) * np.sin(2 * np.pi * (3 + 3 * c) * t + r.uniform(0, 6))[:, None]
    np.save(folder / "signals_100hz.npy", np.round(1000 * X).astype("<i2"))
    patient = np.arange(n, dtype=float)
    for i in range(1, n):                                                       # every fourth recording repeats the previous patient
        if i % 4 == 0 and fold[i] >= 9 and fold[i] == fold[i - 1]:
            patient[i] = patient[i - 1]
    value = lambda i, k: 0. if i % 7 == 0 and len(codes[i]) > 1 and k == codes[i][1] else 100.
    pd.DataFrame({"ecg_id": np.arange(1, n + 1), "patient_id": patient, "strat_fold": fold,
                  "scp_codes": [str({**{k: value(i, k) for k in c}, "SR": 0.}) for i, c in enumerate(codes)]}).to_csv(folder / "ptbxl_database.csv", index=False)
    pd.DataFrame({"diagnostic": [1.] * 5 + [np.nan], "diagnostic_class": [*CODES.values(), None]}, index=[*CODES, "SR"]).to_csv(folder / "scp_statements.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    for k in ("train", "validation", "test"):
        ap.add_argument(f"--{k}", type=int, required=True)
    a = ap.parse_args()
    make(a.folder, a.train, a.validation, a.test)
