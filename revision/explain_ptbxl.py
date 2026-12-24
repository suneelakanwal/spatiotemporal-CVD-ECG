"""Interpretability checks for the PTB-XL branch on the test fold (Section 5.4).
(1) SHAP values (expected gradients) of the 24 lead descriptors for P(Non-NORM), waveform branch held at its observed value
(2) deletion test for the SHAP ranking  (3) attention: stability across seeds, occlusion test, overlap with QRS energy
usage: python explain_ptbxl.py DATA.npz RUN_DIR OUT.npz SEEDS"""
import json, sys
import numpy as np, torch
from scipy.stats import spearmanr
from models import ECGNet
from run_ptbxl import windows
torch.set_num_threads(2)
data, runs, out, seeds = sys.argv[1:4] + [[int(s) for s in sys.argv[4].split(",")]]
d = np.load(data); X = np.load(data.replace(".npz", "_X.npy"), mmap_mode="r"); Y, n, sp = d["Y"], d["n"], d["split"]
te, tr = np.where((n == 1) & (sp == 2))[0], np.where((n == 1) & (sp == 0))[0]
rng = np.random.default_rng(0)


def load(s):
    c = torch.load(f"{runs}/proposed__s{s}.pt", weights_only=False)
    m = ECGNet(**{"lead_pool": c["hp"]["lead_pool"], **c["cfg"]}); m.load_state_dict(c["state"]); m.eval()
    return m, c["stats"]


@torch.no_grad()
def temporal(m, x):
    B, T, L = x.shape
    c, a = m.t(x.transpose(1, 2).reshape(B * L, T, 1)); c = c.view(B, L, -1)
    return (c if m.gc is None else c * m.gc).mean(1), a.view(B, L, T)


def head(m, nodes, c):
    z = m.gat(nodes); z = (z if m.gz is None else z * m.gz).mean(1)
    return m.head(z, c)


pn = lambda o: 1 - o.softmax(1)[:, 0]          # P(Non-NORM)
imp, res, att = [], {}, []
bg_rec = rng.choice(tr, 256, replace=False); sub = rng.choice(te, 400, replace=False)
qrs_ov, rows, dele = [], [], []
for s in seeds:
    m, stats = load(s)
    x, nd = windows(X, te, [4] * len(te), stats)
    _, bg = windows(X, bg_rec, [4] * 256, stats)
    c = torch.cat([temporal(m, b)[0] for b in x.split(64)])
    phi = torch.zeros_like(nd); S = 64
    for _ in range(S):
        b = bg[torch.randint(256, (len(nd),))]; al = torch.rand(len(nd), 1, 1)
        q = (b + al * (nd - b)).requires_grad_(True)
        g, = torch.autograd.grad(pn(head(m, q, c)).sum(), q)
        phi += g * (nd - b) / S
    I = phi.abs().mean(0).numpy(); imp.append(I.T.ravel())        # 12 means then 12 SDs
    with torch.no_grad():
        base = pn(head(m, nd, c)); mean_bg = bg.mean(0)
        def drop(order, k):
            q = nd.clone()
            for j in order[:k]: q[:, j % 12, j // 12] = mean_bg[j % 12, j // 12]
            return float((pn(head(m, q, c)) - base).abs().mean())
        o = np.argsort(-imp[-1])
        dele.append([[drop(o, k), drop(o[::-1], k), np.mean([drop(rng.permutation(24), k) for _ in range(20)])] for k in (1, 3, 6, 12)])
    if s == seeds[0]:
        np.savez(out, phi=phi.numpy(), nodes=nd.numpy(), rec=te)
    # attention
    xs, ns = windows(X, sub, [4] * len(sub), stats)
    cs, a = temporal(m, xs); att.append(a.numpy()); T = a.shape[2]; k = T // 10
    with torch.no_grad():
        p0 = head(m, ns, cs).softmax(1); cl = p0.argmax(1); p0 = p0.gather(1, cl[:, None])[:, 0]
        r = {}
        order = a.argsort(2, descending=True)
        for name, idx in (("top", order[:, :, :k]), ("bottom", order[:, :, -k:]), ("random", torch.rand_like(a).argsort(2)[:, :, :k])):
            q = xs.transpose(1, 2).clone().scatter_(2, idx, 0.0).transpose(1, 2)     # 0 = lead mean after z-scoring
            p = head(m, ns, temporal(m, q)[0]).softmax(1).gather(1, cl[:, None])[:, 0]
            r[name] = (p0 - p).abs().numpy()
    rows.append({kk: float(v.mean()) for kk, v in r.items()})
    if s == seeds[0]:
        dd = r["top"] - r["random"]; b = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
        res["occlusion_top_minus_random_ci"] = np.percentile(b, [2.5, 97.5]).tolist()
    # share of attention on the 10% of samples with the largest slope energy (QRS), chance = 0.10
    e = torch.gradient(xs, dim=1)[0].pow(2).sum(2)
    e = torch.nn.functional.avg_pool1d(e[:, None], 9, 1, 4)[:, 0]
    w = e.argsort(1, descending=True)[:, :k]
    qrs_ov.append(float(a.mean(1).gather(1, w).sum(1).mean()))
res["attention_occlusion"] = rows; res["attention_mass_on_qrs_top10pct"] = qrs_ov
res["shap_rank_corr_between_seeds"] = [float(spearmanr(imp[i], imp[j])[0]) for i in range(len(imp)) for j in range(i)]
res["attention_corr_between_seeds"] = [float(np.mean([spearmanr(u.ravel(), v.ravel())[0] for u, v in zip(att[i], att[j])])) for i in range(len(att)) for j in range(i)]
res["attention_uniformity_max_over_mean"] = [float((a.max(2) * a.shape[2]).mean()) for a in att]
res["deletion_k_1_3_6_12__top_bottom_random"] = np.mean(dele, 0).tolist()
res["importance_mean"] = np.mean(imp, 0).tolist()
json.dump(res, open(out.replace(".npz", ".json"), "w"), indent=1); print(json.dumps(res, indent=1))
