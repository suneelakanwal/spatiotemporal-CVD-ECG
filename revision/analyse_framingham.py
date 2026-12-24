"""Aggregate Framingham runs. The primary threshold maximises macro F1 on the validation part (macro F1 is the paper's primary metric);
Youden and best-accuracy thresholds are reported as alternatives. usage: python analyse_framingham.py RUN_DIR OUT.json"""
import glob, json, sys
import numpy as np
from stats import auc, binary, corrected_t, holm, t_ci
runs, out = sys.argv[1:3]


def threshold(y, p, rule="macro_f1"):
    """Vectorised search over all candidate cut-offs on the validation part."""
    o = np.argsort(-p, kind="stable"); t = y[o]; P, N = t.sum(), (1 - t).sum()
    tp, fp = np.cumsum(t), np.cumsum(1 - t); last = np.r_[p[o][1:] != p[o][:-1], True]
    fn, tn = P - tp, N - fp
    s = {"macro_f1": tp / (2 * tp + fp + fn) + tn / np.maximum(2 * tn + fp + fn, 1), "youden": tp / P + tn / N, "accuracy": tp + tn}[rule]
    return float(p[o][np.argmax(np.where(last, s, -np.inf))])


def fix(r):
    r["th"] = threshold(r["yv"], r["pv"]); return r


R = {}
for f in glob.glob(f"{runs}/*.npz"):
    kind, name, fold, seed = f.split("/")[-1][:-4].split("__")
    if kind != "grid":
        R.setdefault(name, {})[(int(fold[1:]), int(seed[1:]))] = fix(dict(np.load(f)))
K = ["acc", "auc", "f1", "macro_f1", "bacc", "ap", "brier", "prec1", "rec1", "prec0", "rec0", "f0"]
res = {}; foldauc = {}; cache = {}
for n, D in R.items():
    M = {k: binary(r["y"], r["pe"], float(r["th"])) for k, r in D.items()}
    M5 = {k: binary(r["y"], r["pe"], 0.5) for k, r in D.items()}
    folds = sorted({k[0] for k in D}); seeds = sorted({k[1] for k in D})
    v = {m: np.array([np.mean([M[f, s][m] for s in seeds]) for f in folds]) for m in K}
    e = dict(n_runs=len(D), folds=len(folds), seeds=len(seeds), acc_at_half=float(np.mean([x["acc"] for x in M5.values()])), rec1_at_half=float(np.mean([x["rec1"] for x in M5.values()])))
    for m in K:
        e[m] = dict(mean=float(v[m].mean()), sd=float(v[m].std(ddof=1)), ci=[float(a) for a in t_ci(v[m])],
                    seed_sd=float(np.std([np.mean([M[f, s][m] for f in folds]) for s in seeds], ddof=1)) if len(seeds) > 1 else None)
    foldauc[n] = v
    # pooled out-of-fold confusion matrix, one model per patient (seed 42)
    e["pooled_cm"] = {c: int(sum(M[f, 42][c] for f in folds)) for c in ("tn", "fp", "fn", "tp")}
    if "params" in D[0, 42]:
        e["params"] = int(D[0, 42]["params"]); e["scalars"] = np.mean([r["scalars"] for r in D.values()], 0).tolist(); e["scalars_sd"] = np.std([r["scalars"] for r in D.values()], 0).tolist()
        e["epochs"] = float(np.mean([len(r["hist"]) for r in D.values()]))
    res[n] = e
# light improvement: average the probabilities of the five seeds; three threshold rules, all set on the validation part
for n in ("proposed", "lr"):
    E = []
    for f in range(5):
        r = [v for (g, s), v in sorted(R[n].items()) if g == f]
        E.append((r[0]["yv"], np.mean([x["pv"] for x in r], 0), r[0]["y"], np.mean([x["pe"] for x in r], 0)))
    res[n]["ensemble"] = {}
    for rule in ("macro_f1", "youden", "accuracy"):
        M = [binary(y, p, threshold(yv, pv, rule)) for yv, pv, y, p in E]
        res[n]["ensemble"][rule] = {k: dict(mean=float(np.mean([m[k] for m in M])), sd=float(np.std([m[k] for m in M], ddof=1)), ci=[float(a) for a in t_ci([m[k] for m in M])]) for k in K}
        res[n]["ensemble"][rule]["cm"] = {c: int(sum(m[c] for m in M)) for c in ("tn", "fp", "fn", "tp")}
names = [n for n in res if n != "proposed"]
for m in ("auc", "acc", "macro_f1"):
    ps = []
    for n in names:
        seeds = sorted({k[1] for k in R[n]})
        ref = np.array([np.mean([binary(R["proposed"][f, s]["y"], R["proposed"][f, s]["pe"], float(R["proposed"][f, s]["th"]))[m] for s in (seeds if len(seeds) > 1 else sorted({k[1] for k in R["proposed"]}))]) for f in range(5)])
        d = ref - foldauc[n][m]; t, p = corrected_t(d); ps.append(p)
        res[n][f"vs_{m}"] = dict(diff=float(d.mean()), t=t, p=p)
    for n, q in zip(names, holm(ps)):
        res[n][f"vs_{m}"]["p_holm"] = float(q)
# paired patient bootstrap of the AUC difference against logistic regression and the fixed-scalar model
rng = np.random.default_rng(0)
for n in ("lr", "fixed_scalars", "W1", "gat_only"):
    if n not in R: continue
    ds = []
    for b in range(1000):
        d = []
        for f in range(5):
            y = R["proposed"][f, 42]["y"]; i = rng.integers(0, len(y), len(y))
            if y[i].sum() < 5: continue
            d.append(np.mean([auc(y[i], R["proposed"][f, s]["pe"][i]) for s in (42, 123, 2025)]) - np.mean([auc(y[i], r["pe"][i]) for (ff, s), r in R[n].items() if ff == f and s in (42, 123, 2025)]))
        ds.append(np.mean(d))
    res[n]["boot_auc_diff_ci"] = np.percentile(ds, [2.5, 97.5]).tolist()
json.dump(res, open(out, "w"), indent=1)
for n, e in sorted(res.items(), key=lambda t: -t[1]["auc"]["mean"]):
    print(f"{n:15s} n={e['n_runs']:2d} auc {e['auc']['mean']:.4f}±{e['auc']['sd']:.4f} acc {e['acc']['mean']:.3f}±{e['acc']['sd']:.3f} mF1 {e['macro_f1']['mean']:.3f} F1 {e['f1']['mean']:.3f} rec {e['rec1']['mean']:.3f} brier {e['brier']['mean']:.3f} p={e.get('vs_auc',{}).get('p',1):.3f}")
