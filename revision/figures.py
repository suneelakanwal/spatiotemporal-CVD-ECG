"""All result figures as vector EPS (Type 42 fonts, no transparency) plus PDF, on the canvas sizes of the original figures.
usage: python figures.py FRAM_CSV FRAM_RUNS PTB.npz PTB_RUNS EXPLAIN.npz FIG_DIR"""
import glob, os, sys
import numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from stats import multi_cm
fram_csv, fram, ptb, pruns, expl, out = sys.argv[1:7]
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 16, "axes.labelsize": 18, "axes.labelweight": "bold", "ps.fonttype": 42, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.framealpha": 1.0, "axes.axisbelow": True})
CL = ["NORM", "MI", "STTC", "CD", "HYP"]
COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]; MK = ["o", "s", "^", "D", "v"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def save(name):
    for e in ("eps", "pdf"):
        plt.savefig(f"{out}/{name}.{e}")
    plt.savefig(f"/tmp/{name}.png", dpi=80); plt.close()


def scatter(P, y, names, name, title):
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    order = np.random.default_rng(0).permutation(len(y))
    for part in np.array_split(order, 12):                      # interleave so no class hides another
        for k, _ in enumerate(names):
            i = part[y[part] == k]; ax.scatter(P[i, 0], P[i, 1], s=20, c=COL[k], marker=MK[k], edgecolors="white", linewidths=0.3, rasterized=False)
    h = [plt.Line2D([], [], ls="", marker=MK[k], color=COL[k], ms=9, label=c) for k, c in enumerate(names)]
    ax.legend(handles=h, title=title, fontsize=13, title_fontsize=13, loc="best"); ax.grid(ls="--", lw=.4, c="0.8")
    ax.set(xlabel="t-SNE Dimension 1", ylabel="t-SNE Dimension 2"); save(name)


def cm(M, names, name):
    N = M / M.sum(1, keepdims=True); k = len(names)
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    im = ax.pcolormesh(N, cmap="Blues", vmin=0, vmax=1, edgecolors="white", linewidth=1); ax.invert_yaxis()
    for i in range(k):
        for j in range(k):
            ax.text(j + .5, i + .5, f"{N[i, j]:.2f}\n({M[i, j]})", ha="center", va="center", fontsize=15, color="white" if N[i, j] > .55 else "black")
    ax.set_xticks(np.arange(k) + .5, names); ax.set_yticks(np.arange(k) + .5, names); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set(xlabel="Predicted Label", ylabel="Actual Label"); fig.colorbar(im, ax=ax, label="Row fraction"); save(name)


def fig_ptb():
    from sklearn.manifold import TSNE
    from models import ECGNet
    from run_ptbxl import windows
    torch.set_num_threads(2)
    r = np.load(f"{pruns}/proposed__s42.npz"); y, q = r["ye"].argmax(1), r["pe"].argmax(1)
    e = np.mean([np.load(f)["pe"] for f in sorted(glob.glob(f"{pruns}/proposed__s*.npz"))], 0).argmax(1)      # seed ensemble
    cm(multi_cm(y, e), CL, "confusion_matrix_balanced_ptbxl")
    cm(multi_cm((y > 0).astype(int), (e > 0).astype(int), 2), ["NORM", "Non-NORM"], "confusion_matrix_triage")
    c = torch.load(f"{pruns}/proposed__s42.pt", weights_only=False)
    m = ECGNet(**{"lead_pool": c["hp"]["lead_pool"], **c["cfg"]}); m.load_state_dict(c["state"]); m.eval()
    X = np.load(ptb.replace(".npz", "_X.npy"), mmap_mode="r"); te = r["te"]; F = []
    with torch.no_grad():
        for b in np.array_split(te, 30): F.append(m(*windows(X, b, [4] * len(b), c["stats"]), return_features=True)[1].numpy())
        F = np.concatenate(F)
        scatter(TSNE(2, perplexity=30, random_state=42, init="pca").fit_transform(F), y, CL, "Fused_D2", "Superclass")
        # attention example: the correctly classified MI test recording with the median confidence
        ok = np.where((y == 1) & (q == 1))[0]; i = ok[np.argsort(r["pe"][ok, 1])[len(ok) // 2]]
        x, nd = windows(X, te[[i]], [4], c["stats"]); a = m(x, nd, return_attention=True)[1][0].numpy()
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained"); L = 1; t = np.arange(200) / 100
    ax.plot(t, x[0, :, L], c=COL[0], lw=1.8, label="ECG, lead II"); ax.set(xlabel="Time within window (s)", ylabel="Amplitude (z-score)", xlim=(0, 2))
    b = ax.twinx(); b.spines["right"].set_visible(True); b.plot(t, a[L] * 200, c=COL[1], lw=1.8, ls="--", label="Attention, lead II")
    b.axhline(1, c="0.5", lw=1, ls=":"); b.set_ylabel("Attention / uniform"); b.set_ylim(0, None)
    h = ax.get_legend_handles_labels(); g = b.get_legend_handles_labels()
    fig.legend(h[0] + g[0], h[1] + g[1], loc="outside upper center", ncol=2, frameon=False, fontsize=14); save("fig_temporal_attention_ptbxl")


def fig_shap():
    d = np.load(expl); phi = np.concatenate([d["phi"][:, :, 0], d["phi"][:, :, 1]], 1); val = np.concatenate([d["nodes"][:, :, 0], d["nodes"][:, :, 1]], 1)
    nm = [f"{l} (mean)" for l in LEADS] + [f"{l} (std)" for l in LEADS]
    o = np.argsort(-np.abs(phi).mean(0))[:12]; cmap = LinearSegmentedColormap.from_list("s", ["#008bfb", "#8b3fd0", "#ff0051"]); rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    for r, j in enumerate(o):
        p, v = phi[:, j], val[:, j]; rk = (np.argsort(np.argsort(v)) / (len(v) - 1))
        h, e = np.histogram(p, 60); den = h[np.clip(np.digitize(p, e) - 1, 0, 59)] / h.max()
        ax.scatter(p, r + rng.uniform(-.38, .38, len(p)) * den, c=rk, cmap=cmap, s=9, linewidths=0)
    ax.axvline(0, c="0.4", lw=1); ax.set_yticks(range(12), [nm[j] for j in o]); ax.invert_yaxis(); ax.grid(axis="x", c="0.88")
    ax.set_xlabel("SHAP value (effect on P(Non-NORM))")
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), ax=ax, aspect=40); cb.set_ticks([0, 1], labels=["Low", "High"]); cb.set_label("Feature value"); save("ecg-shap")


def fig_fram():
    from sklearn.manifold import TSNE
    from run_framingham import fold_data, train_net
    import json
    hp = json.load(open(f"{fram}/selected_hp.json"))["0"]
    D = fold_data(fram_csv, 0, hp.pop("sampler")); torch.set_num_threads(2)
    r, net, X, G = train_net(D, 42, keep=True, **hp); net.eval()
    n0 = len(D["Xt"]) + len(D["Xv"]); idx = torch.arange(n0, len(X))
    with torch.no_grad(): F = net(X, idx, G, return_features=True)[1].numpy()
    scatter(TSNE(2, perplexity=30, random_state=42, init="pca").fit_transform(F), D["ye"], ["No CHD (0)", "CHD (1)"], "tsne_learned_fused_representationd1", "TenYearCHD")
    # calibration, pooled out-of-fold predictions, seed 42
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained"); ax.plot([0, 1], [0, 1], c="0.5", ls=":", lw=1.5)
    for k, (n, l) in enumerate((("proposed", "Proposed (no resampling)"), ("smote", "Proposed (SMOTE)"), ("lr", "Logistic regression"))):
        R = [np.load(f"{fram}/{'base' if n == 'lr' else 'net'}__{n}__f{f}__s42.npz") for f in range(5)]
        p, y = np.concatenate([a["pe"] for a in R]), np.concatenate([a["y"] for a in R]); g = np.array_split(np.argsort(p), 10)
        ax.plot([p[i].mean() for i in g], [y[i].mean() for i in g], marker=MK[k], c=COL[k], lw=1.8, ms=8, label=l)
    ax.set(xlabel="Predicted 10-year risk", ylabel="Observed CHD frequency", xlim=(0, 1), ylim=(0, 1)); ax.grid(c="0.9"); ax.legend(fontsize=13); save("calibration_framingham")
    # patient-graph example: first test patient of fold 0, its training neighbours, GAT attention (last layer)
    with torch.no_grad(): net(X, idx[:1], G)
    src, _ = net.last_edges; a = net.last_attention[:, 0].numpy(); s = src.numpy(); me = int(idx[0]); w = G.incoming(idx[:1])[3].numpy()
    c = [D["names"].index(f) for f in ("age", "sysBP", "totChol", "BMI", "glucose")]
    json.dump(dict(patient=int(D["te"][0]), label=int(D["ye"][0]), prob=float(r["pe"][0]), th=r["th"], features=["age", "sysBP", "totChol", "BMI", "glucose"], values=X[me, c].tolist(), self_attention=float(a[s == me][0]),
         neighbours=[dict(id=int(j), synthetic=bool(j >= D["n_real"]), y=int(D["yt"][j]), alpha=float(a[k]), w=float(w[k]), values=X[j, c].tolist()) for k, j in enumerate(s) if j != me]), open(f"{out}/../results/patient_graph.json", "w"), indent=1)


if __name__ == "__main__":
    for f in (fig_fram, fig_ptb, fig_shap):
        if len(sys.argv) < 8 or f.__name__ in sys.argv[7]: f(); print(f.__name__, flush=True)
