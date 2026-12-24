"""Aggregate PTB-XL runs on the test fold. usage: python analyse_ptbxl.py RUN_DIR OUT.json"""
import glob, json, sys
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from stats import binary, boot_p, cluster_boot, from_cm, holm
runs, out = sys.argv[1:3]
R = {}
for f in sorted(glob.glob(f"{runs}/*.npz")):
    n, s = f.split("/")[-1][:-4].split("__s"); R.setdefault(n, {})[int(s)] = dict(np.load(f))
# light improvement: average the probabilities of all seeds of one configuration
for n in ("proposed", "cnn", "multilabel", "cnn_multilabel"):
    if n in R:
        v = list(R[n].values()); R[n + "_ensemble"] = {0: {**{k: v[0][k] for k in ("yv", "ye", "patient", "params")}, "scalars": np.ones(2), "pv": np.mean([x["pv"] for x in v], 0), "pe": np.mean([x["pe"] for x in v], 0)}}
ref = R["proposed"]; y = next(iter(ref.values()))["ye"].argmax(1); pat = next(iter(ref.values()))["patient"]
res = {}


def cm_stats(q, w):
    M = np.bincount(y * 5 + q, weights=w, minlength=25).reshape(5, 5); r = from_cm(M)
    return np.array([r["acc"], r["macro_f1"], r["bacc"]])


def multi(r):
    q = r["pe"].argmax(1); r0 = from_cm(np.bincount(y * 5 + q, minlength=25).reshape(5, 5))
    a = [roc_auc_score(y == c, r["pe"][:, c]) for c in range(5)]
    return {**{k: (v.tolist() if hasattr(v, "tolist") else float(v)) for k, v in r0.items()}, "auc": float(np.mean(a)), "auc_c": a,
            "cm": np.bincount(y * 5 + q, minlength=25).reshape(5, 5).tolist()}


for n, D in R.items():
    if "multilabel" in n:
        E = []
        for r in D.values():
            th = [max(np.linspace(.05, .95, 91), key=lambda t: f1_score(r["yv"][:, c], r["pv"][:, c] >= t)) for c in range(5)]
            q = r["pe"] >= np.array(th)
            E.append(dict(auc=roc_auc_score(r["ye"], r["pe"]), auc_c=roc_auc_score(r["ye"], r["pe"], average=None), macro_f1=f1_score(r["ye"], q, average="macro"),
                          f1=f1_score(r["ye"], q, average=None), exact=(q == r["ye"]).all(1).mean(), label_acc=(q == r["ye"]).mean()))
        r = next(iter(D.values())); P = np.mean([v["pe"] for v in D.values()], 0)
        def wauc(w):
            o = []
            for c in range(5):
                i = np.argsort(P[:, c]); t, ww = r["ye"][i, c], w[i]; cn = np.cumsum(ww * (1 - t)); o.append((cn * ww * t).sum() / (cn[-1] * (ww * t).sum()))
            return np.mean(o)
        B = cluster_boot(r["patient"], wauc, 1000)
        res[n] = dict(seeds=len(E), n_test=len(r["ye"]), **{k: np.mean([e[k] for e in E], 0).tolist() for k in E[0]},
                      sd={k: np.std([e[k] for e in E], axis=0, ddof=1).tolist() if len(E) > 1 else None for k in E[0]}, auc_ci_ensemble=np.percentile(B, [2.5, 97.5]).tolist())
        continue
    E = [multi(r) for r in D.values()]
    e = dict(seeds=len(E), params=int(next(iter(D.values()))["params"]))
    for k in E[0]:
        v = np.array([x[k] for x in E], float); e[k] = v.mean(0).tolist(); e[k + "_sd"] = v.std(0, ddof=1).tolist() if len(E) > 1 else None
    Q = [r["pe"].argmax(1) for r in D.values()]
    B = cluster_boot(pat, lambda w: np.mean([cm_stats(q, w) for q in Q], 0))
    e["ci"] = dict(zip(("acc", "macro_f1", "bacc"), np.percentile(B, [2.5, 97.5], 0).T.tolist())); e["_B"] = B
    e["majority_share"] = float(np.mean([np.bincount(q, minlength=5).max() / len(q) for q in Q])); e["min_class_recall"] = float(min(min(x["rec"]) for x in E))
    e["scalars"] = [r["scalars"].tolist() for r in D.values()]
    if "hist" in next(iter(D.values())):
        e["val_best"] = [float(np.nanmax(r["hist"][:, 1])) for r in D.values()]
    # triage: NORM vs Non-NORM. argmax rule and threshold fixed on fold 9 (Youden)
    T = []
    for r in D.values():
        sv, se = 1 - r["pv"][:, 0], 1 - r["pe"][:, 0]; yv = (r["yv"].argmax(1) != 0).astype(int)
        th = max(np.unique(sv)[::3], key=lambda t: ((sv >= t) & (yv == 1)).sum() / yv.sum() - ((sv >= t) & (yv == 0)).sum() / (1 - yv).sum())
        t95 = np.quantile(sv[yv == 1], .05)
        bi = (y != 0).astype(int)
        T.append(dict(argmax=binary(bi, (r["pe"].argmax(1) != 0).astype(float), .5) | {"auc": roc_auc_score(bi, se)}, youden=binary(bi, se, th), sens95=binary(bi, se, t95)))
    e["triage"] = {m: {k: float(np.mean([t[m][k] for t in T])) for k in T[0][m]} for m in T[0]}
    e["triage_sd"] = {m: {k: float(np.std([t[m][k] for t in T], ddof=1)) for k in T[0][m]} for m in T[0]} if len(T) > 1 else None
    e["triage_seed0"] = T[0]
    # which pathologies does the binary view hide / miss
    q0 = Q[0]; e["missed_as_norm"] = [int(((y == c) & (q0 == 0)).sum()) for c in range(5)]; e["nonnorm_confused"] = int(((y != 0) & (q0 != 0) & (q0 != y)).sum())
    res[n] = e
names = [n for n in res if n != "proposed" and not n.endswith("_ensemble") and "_B" in res[n]]
for j, m in enumerate(("acc", "macro_f1", "bacc")):
    ps = [boot_p(res["proposed"]["_B"][:, j] - res[n]["_B"][:, j]) for n in names]
    for n, p, h in zip(names, ps, holm(ps)):
        d = res["proposed"]["_B"][:, j] - res[n]["_B"][:, j]
        res[n][f"vs_{m}"] = dict(diff=res["proposed"][m] - res[n][m], ci=np.percentile(d, [2.5, 97.5]).tolist(), p=p, p_holm=float(h))
if "cnn_ensemble" in res:                                    # ensemble against ensemble
    a, b = res["proposed_ensemble"], res["cnn_ensemble"]; d = a["_B"][:, 1] - b["_B"][:, 1]
    b["vs_macro_f1"] = dict(diff=a["macro_f1"] - b["macro_f1"], ci=np.percentile(d, [2.5, 97.5]).tolist(), p=boot_p(d), p_holm=boot_p(d))
for e in res.values(): e.pop("_B", None)
json.dump(res, open(out, "w"), indent=1)
for n, e in res.items():
    if "acc" in e: print(f"{n:15s} s={e['seeds']} acc {e['acc']:.4f} {e['ci']['acc']} mF1 {e['macro_f1']:.4f} sd {e['macro_f1_sd']} auc {e['auc']:.4f} triage acc {e['triage']['argmax']['acc']:.4f} auc {e['triage']['argmax']['auc']:.4f}", e.get("vs_macro_f1", {}).get("p_holm"))
    else: print(n, {k: v for k, v in e.items() if k in ("seeds", "auc", "macro_f1", "exact")})
