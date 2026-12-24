"""Validation-only selection of learning rate and lead pooling for the PTB-XL branch (fold 9; fold 10 unused)."""
import sys
from multiprocessing import get_context
from run_ptbxl import job, HP
if __name__ == "__main__":
    data, out = sys.argv[1:3]
    J = [(data, f"{out}/{t}", "proposed", 42, {**HP, **h}) for t, h in
         (("lr3e-3_mean", dict(lead_pool=False)), ("lr3e-3_lead", {}), ("lr1e-3_lead", dict(lr=1e-3)), ("lr1e-3_mean", dict(lr=1e-3, lead_pool=False)))]
    import os
    for j in J: os.makedirs(j[1], exist_ok=True)
    with get_context("spawn").Pool(int(sys.argv[3])) as P:
        list(P.imap_unordered(job, J, chunksize=1))
