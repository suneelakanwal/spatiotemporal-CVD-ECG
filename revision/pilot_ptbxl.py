"""Validation-only selection of learning rate and lead pooling for the PTB-XL branch (fold 9; fold 10 unused).
usage: python pilot_ptbxl.py DATA.npz OUT_DIR WORKERS EPOCHS"""
import sys
from multiprocessing import get_context
from run_ptbxl import job, HP
if __name__ == "__main__":
    data, out, workers, epochs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    J = [(data, f"{out}/{t}", "proposed", 42, {**HP, "epochs": epochs, **h}) for t, h in
         (("lr3e-3_mean", dict(lead_pool=False)), ("lr3e-3_lead", {}), ("lr1e-3_lead", dict(lr=1e-3)), ("lr1e-3_mean", dict(lr=1e-3, lead_pool=False)))]
    import os
    for j in J: os.makedirs(j[1], exist_ok=True)
    with get_context("spawn").Pool(workers, maxtasksperchild=1) as P:
        list(P.imap_unordered(job, J, chunksize=1))
