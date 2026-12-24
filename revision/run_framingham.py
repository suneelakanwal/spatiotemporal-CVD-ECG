"""Leakage-free 5-fold cross-validation on Framingham. Every fitted step sees the training part only:
split -> imputer -> scaler -> resampling (if selected) -> k-NN graph -> training. Validation and test patients receive
edges from training patients but never send any, so no test information reaches another patient.
usage: python run_framingham.py DATA_CSV OUT_DIR [workers]"""
import json, os, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import get_context
import numpy as np, pandas as pd, torch
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from imblearn.over_sampling import SMOTE, SMOTENC
from models import FraminghamNet, focal_bce, n_params
warnings.filterwarnings("ignore")

CAT = ["male", "education", "currentSmoker", "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes"]
SEEDS = [42, 123, 2025, 7, 21]
GRID = [dict(sampler=s, lr=lr, dropout=d, wd=w) for s in ("smote", "none") for lr in (1e-3, 3e-4, 1e-4) for d in (0.3, 0.5) for w in (1e-4, 1e-2)]
# second block: derived clinical inputs, patient-graph definition and loss, all without resampling and with strong regularisation
GRID += [dict(sampler="none", feats=f, metric=m, k=k, loss=l, lr=lr, dropout=0.5, wd=1e-2)
         for f in ("raw", "clinical") for m, k in (("euclid", 5), ("euclid", 20), ("risk", 20)) for l in ("focal", "bce") for lr in (3e-4, 1e-4)]
N_SPLITS = 5


def clinical(A, names):
    """Eight terms derived from the recorded variables: blood-pressure components and the classical interactions with age and sex."""
    v = {n: A[:, i] for i, n in enumerate(names)}; age = (v["age"] - 50) / 10
    return np.column_stack([A, v["sysBP"] - v["diaBP"], np.log(v["glucose"]), age ** 2, age * v["male"], age * v["cigsPerDay"] / 10,
                            age * (v["sysBP"] - 130) / 20, age * (v["totChol"] - 235) / 40, v["male"] * v["cigsPerDay"] / 10])


def fold_data(csv, fold, sampler="smote", feats="raw"):
    df = pd.read_csv(csv)
    y = df.pop("TenYearCHD").to_numpy()
    X = df.to_numpy(float)
    if sampler == "leaky":        # deliberately wrong order, only to measure how much it inflates the metrics
        X = IterativeImputer(max_iter=15, random_state=42).fit_transform(X)
        X, y = SMOTE(random_state=42).fit_resample(RobustScaler().fit_transform(X), y)
    tr, te = list(StratifiedKFold(N_SPLITS, shuffle=True, random_state=42).split(X, y))[fold]
    tr, va = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=42)
    imp = IterativeImputer(max_iter=15, random_state=42).fit(X[tr])
    lo, hi = np.nanmin(X[tr], 0), np.nanmax(X[tr], 0)
    cat = [df.columns.get_loc(c) for c in CAT]
    def impute(A):
        B = np.clip(imp.transform(A), lo, hi)
        B[:, cat] = np.round(B[:, cat])
        return B
    A = {k: impute(X[i]) for k, i in (("tr", tr), ("va", va), ("te", te))}
    if feats == "clinical":
        A = {k: clinical(v, list(df.columns)) for k, v in A.items()}
    sc = RobustScaler().fit(A["tr"])
    A = {k: sc.transform(v) for k, v in A.items()}
    Xt, yt = A["tr"], y[tr]
    if sampler == "smote":
        Xt, yt = SMOTE(random_state=42).fit_resample(Xt, yt)
    elif sampler == "smotenc":
        Xt, yt = SMOTENC(cat, random_state=42).fit_resample(Xt, yt)
    return dict(Xt=Xt, yt=yt, Xv=A["va"], yv=y[va], Xe=A["te"], ye=y[te], te=te, names=list(df.columns), n_real=len(tr))


class Graph:
    """k-NN graph: Gaussian-kernel weights, symmetrised among training nodes, self-loops."""

    def __init__(self, Xt, Xq, k):
        n, m = len(Xt), len(Xq)
        nn_ = NearestNeighbors(n_neighbors=k + 1).fit(Xt)
        d, i = nn_.kneighbors(Xt)
        d, i = d[:, 1:], i[:, 1:]
        self.sigma = s = np.median(d) + 1e-8
        E = {}
        src, dst = i.ravel(), np.repeat(np.arange(n), k)
        w = np.exp(-d.ravel() ** 2 / (2 * s * s))
        keys = np.concatenate([dst * n + src, src * n + dst])
        keys, first = np.unique(keys, return_index=True)
        w = np.concatenate([w, w])[first]
        dst, src = keys // n, keys % n
        dq, iq = nn_.kneighbors(Xq, n_neighbors=k)
        allN = np.arange(n + m)
        dst = np.concatenate([dst, n + np.repeat(np.arange(m), k), allN])
        src = np.concatenate([src, iq.ravel(), allN])
        w = np.concatenate([w, np.exp(-dq.ravel() ** 2 / (2 * s * s)), np.ones(n + m)])
        o = np.lexsort((src, dst))
        self.src = torch.tensor(src[o]); self.w = torch.tensor(np.maximum(w[o], 1e-6), dtype=torch.float32)
        cnt = np.bincount(dst, minlength=n + m)
        self.ptr = torch.tensor(np.r_[0, np.cumsum(cnt)]); self.cnt = torch.tensor(cnt)

    def incoming(self, nodes):
        """Unique source nodes and re-indexed edges pointing at `nodes`."""
        c = self.cnt[nodes]
        i = torch.repeat_interleave(torch.arange(len(nodes)), c)
        off = torch.arange(len(i)) - torch.repeat_interleave(torch.cumsum(c, 0) - c, c)
        e = self.ptr[nodes][i] + off
        u, j = torch.unique(self.src[e], return_inverse=True)
        return u, j, i, self.w[e]


def youden(y, p):
    f, t, th = roc_curve(y, p)
    k = np.argmax(t - f)
    return float(np.clip(th[k], 0, 1))


def train_net(D, seed, lr=1e-3, dropout=0.3, wd=1e-4, W=5, k=5, epochs=20, patience=6, metric="euclid", loss="focal", model_kw=None, keep=False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    s = 1.0
    if metric == "risk":          # distances weighted by the logistic-regression coefficients of the training part
        sd = D["Xt"].std(0) + 1e-9
        s = np.abs(LogisticRegression(C=0.1, max_iter=5000).fit(D["Xt"] / sd, D["yt"]).coef_[0]) / sd
    G = Graph(D["Xt"] * s, np.vstack([D["Xv"], D["Xe"]]) * s, k)
    crit = focal_bce if loss == "focal" else torch.nn.functional.binary_cross_entropy_with_logits
    X = torch.tensor(np.vstack([D["Xt"], D["Xv"], D["Xe"]]), dtype=torch.float32)
    y = torch.tensor(D["yt"], dtype=torch.float32)
    n, nv = len(D["Xt"]), len(D["Xv"])
    net = FraminghamNet(X.shape[1], dropout=dropout, **(model_kw or {}))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    def predict(idx):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(X, b, G, W) for b in idx.split(512)]).squeeze(1).sigmoid().numpy()
    va, te = torch.arange(n, n + nv), torch.arange(n + nv, len(X))
    best, state, bad, hist = -1, None, 0, []
    for ep in range(epochs):
        net.train(); tot = 0
        for b in torch.tensor(rng.permutation(n)).split(32):
            L = crit(net(X, b, G, W).squeeze(1), y[b])
            opt.zero_grad(); L.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            tot += L.item() * len(b)
        auc = roc_auc_score(D["yv"], predict(va)); hist.append((tot / n, auc))
        if auc > best:
            best, bad = auc, 0
            state = {a: t.clone() for a, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state)
    pv, pe = predict(va), predict(te)
    r = dict(pv=pv, pe=pe, th=youden(D["yv"], pv), val_auc=best, hist=np.array(hist), params=n_params(net),
             scalars=net.head.scalars.detach().numpy() if net.head.scalars is not None else np.ones(2))
    return (r, net, X, G) if keep else r


CONFIGS = {
    "proposed": {}, "fixed_scalars": dict(model_kw=dict(fusion="fixed")),
    "config1": dict(model_kw=dict(gat_layers=1, lstm_layers=1, fusion="simple")),
    "config2": dict(model_kw=dict(gat_layers=2, lstm_layers=1, fusion="simple")),
    "config3": dict(model_kw=dict(fusion="simple")), "config4": dict(model_kw=dict(fusion="expand")),
    "no_attention": dict(model_kw=dict(attention=False)),
    "gat_only": dict(model_kw=dict(use_lstm=False)), "bilstm_only": dict(model_kw=dict(use_gat=False)),
    "W1": dict(W=1), "W3": dict(W=3), "W10": dict(W=10), "k3": dict(k=3), "k10": dict(k=10),
    "act_leaky_relu": dict(model_kw=dict(act="leaky_relu")), "act_prelu": dict(model_kw=dict(act="prelu")),
    "act_gelu": dict(model_kw=dict(act="gelu")), "act_swish": dict(model_kw=dict(act="swish")),
    "smote_before_split": dict(sampler="leaky"), "smote": dict(sampler="smote"), "smotenc": dict(sampler="smotenc"),
}


def baseline(name, Ds, seed):
    """Reference models. Their main regularization parameter is chosen by validation AUC, as for the proposed model."""
    grid = {"lr": [LogisticRegression(C=c, max_iter=5000) for c in (0.01, 0.1, 1.0)],
            "rf": [RandomForestClassifier(400, min_samples_leaf=n, random_state=seed) for n in (5, 20, 50)],
            "gb": [GradientBoostingClassifier(n_estimators=n, max_depth=d, learning_rate=0.05, random_state=seed) for n in (50, 100, 200) for d in (1, 3)],
            "mlp": [MLPClassifier((128, 64), alpha=a, learning_rate_init=1e-3, max_iter=n, random_state=seed) for a in (1e-2, 1.0, 10.0) for n in (5, 20)]}
    best = None
    for D, m in ((D, m) for D in Ds for m in grid[name.replace("_leaky", "")]):
        m.fit(D["Xt"], D["yt"])
        pv = m.predict_proba(D["Xv"])[:, 1]; v = roc_auc_score(D["yv"], pv)
        if best is None or v > best["val_auc"]:
            best = dict(pv=pv, pe=m.predict_proba(D["Xe"])[:, 1], th=youden(D["yv"], pv), val_auc=v)
    return best


def job(a):
    csv, out, kind, name, fold, seed, hp = a
    torch.set_num_threads(1)
    f = f"{out}/{kind}__{name}__f{fold}__s{seed}.npz"
    if os.path.exists(f):
        return f
    kw = dict(CONFIGS.get(name, {})) if kind == "net" else dict(sampler="leaky") if name.endswith("_leaky") else {}
    hp = dict(hp); kw = {"sampler": hp.pop("sampler", "none"), **kw}
    sampler = kw.pop("sampler"); D = fold_data(csv, fold, sampler, hp.pop("feats", "raw"))
    if kind == "base":            # both input sets are offered to the baselines as well
        r = baseline(name, [D] if sampler == "leaky" else [D, fold_data(csv, fold, sampler, "clinical")], seed)
    else:
        r = train_net(D, seed, **{**hp, **kw})
    np.savez(f, y=D["ye"], yv=D["yv"], idx=D["te"], **r)
    return f


def main():
    csv, out = sys.argv[1:3]; workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    os.makedirs(out, exist_ok=True); t = time.time()
    with get_context("spawn").Pool(workers) as P:
        # 1. nested selection: each outer fold picks resampling, learning rate, dropout and weight decay on its own validation part
        list(P.imap_unordered(job, [(csv, out, "grid", str(g), f, 42, GRID[g]) for f in range(N_SPLITS) for g in range(len(GRID))]))
        hp = {}
        for f in range(N_SPLITS):
            v = [float(np.load(f"{out}/grid__{g}__f{f}__s42.npz")["val_auc"]) for g in range(len(GRID))]
            hp[f] = GRID[int(np.argmax(v))]
        json.dump(hp, open(f"{out}/selected_hp.json", "w")); print("selected", hp, round(time.time() - t), "s", flush=True)
        # 2. all configurations with the selected values
        J = [(csv, out, "net", c, f, s, hp[f]) for c in CONFIGS for f in range(N_SPLITS)
             for s in (SEEDS if c in ("proposed", "fixed_scalars") else SEEDS[:3])]
        J += [(csv, out, "base", b, f, 42, {}) for b in ("lr", "rf", "gb", "mlp", "rf_leaky", "lr_leaky") for f in range(N_SPLITS)]
        for i, _ in enumerate(P.imap_unordered(job, J)):
            if i % 40 == 0:
                print(i, "/", len(J), round(time.time() - t), "s", flush=True)
    print("done", round(time.time() - t), "s")


if __name__ == "__main__":
    main()
