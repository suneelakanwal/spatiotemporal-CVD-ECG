"""Logistic regression on the 24 lead descriptors, same cohort, folds and recording-level scoring as run_ptbxl.py.
usage: python baseline_ptbxl.py DATA.npz OUT_DIR"""
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from run_ptbxl import node_stats, windows
data, out = sys.argv[1:3]
d = np.load(data); X = np.load(data.replace(".npz", "_X.npy"), mmap_mode="r"); Y, n, sp = d["Y"], d["n"], d["split"]
tr, va, te = (np.where((n == 1) & (sp == s))[0] for s in range(3))
st = node_stats(X, tr)
def feat(rec): return np.mean([np.concatenate([windows(X, r, [k] * len(r), st)[1].flatten(1).numpy() for r in np.array_split(rec, 40)]) for k in range(9)], 0)
Ft, Fv, Fe = map(feat, (tr, va, te)); y = Y.argmax(1); w = np.sqrt(1 / Y[tr].mean(0))
best = max((LogisticRegression(C=C, max_iter=3000, class_weight=dict(enumerate(w))).fit(Ft, y[tr]) for C in (.01, .1, 1, 10)),
           key=lambda m: -np.mean((m.predict(Fv) != y[va])))
np.savez(f"{out}/lr_descriptors__s0.npz", pv=best.predict_proba(Fv), pe=best.predict_proba(Fe), yv=Y[va], ye=Y[te], te=te,
         patient=d["patient"][te], params=best.coef_.size + 5, scalars=np.ones(2))
