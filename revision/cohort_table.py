"""Counts per fold for Table 1. usage: python cohort_table.py DATA.npz OUT.json"""
import json, sys
import numpy as np
d = np.load(sys.argv[1]); Y, n, sp, p = d["Y"], d["n"], d["split"], d["patient"]; r = {}
for k, s in enumerate(("Train (1--8)", "Validation (9)", "Test (10)")):
    for pre, m in (("", (sp == k) & (n == 1)), ("ml ", (sp == k) & (n > 0))):
        r[pre + s] = dict(records=int(m.sum()), patients=len(np.unique(p[m])), counts=Y[m].sum(0).tolist())
json.dump(r, open(sys.argv[2], "w"), indent=1); print(r)
