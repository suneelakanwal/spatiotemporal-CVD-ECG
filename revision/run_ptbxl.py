"""Train and evaluate on PTB-XL with real SCP superclass labels and the official folds (1-8 / 9 / 10).

Each epoch draws one random 2 s window per training recording. At test time the class probabilities of all nine
windows are averaged, so every metric is computed per recording. Checkpoints are selected on fold 9 only.
Runs on a GPU (float32) when one is available, otherwise on the CPU (bfloat16 autocast).
usage: python run_ptbxl.py DATA.npz OUT_DIR JOBS [workers]     JOBS: comma list of name:seed"""
import json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import current_process, get_context
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from models import ECGNet, focal_ce, n_params

CONFIGS = {
    "proposed": {}, "fixed_scalars": dict(fusion="fixed"),
    "config1": dict(gat_layers=1, lstm_layers=1, fusion="simple"), "config2": dict(lstm_layers=1, fusion="simple"),
    "config3": dict(fusion="simple"), "config4": dict(fusion="expand"),
    "no_attention": dict(attention=False), "gat_only": dict(use_lstm=False), "bilstm_only": dict(use_gat=False),
    "mean_pool": dict(lead_pool=False), "multilabel": {}, "cnn": None, "cnn_multilabel": None,
}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HP = dict(lr=3e-3, epochs=12, batch=32, dropout=0.3, lead_pool=True)


class CNN(nn.Module):
    """Plain residual 1-D CNN reference, trained and scored under the same protocol."""

    def __init__(self, n_out):
        super().__init__()
        def conv(i, o, s): return nn.Sequential(nn.Conv1d(i, o, 7, s, 3, bias=False), nn.BatchNorm1d(o), nn.ReLU())
        self.stem = conv(12, 48, 1)
        self.blocks = nn.ModuleList([nn.Sequential(conv(i, o, 2), nn.Dropout(.2), nn.Conv1d(o, o, 7, 1, 3, bias=False), nn.BatchNorm1d(o))
                                     for i, o in ((48, 48), (48, 96), (96, 128), (128, 128))])
        self.skip = nn.ModuleList([nn.Conv1d(i, o, 1, 2) for i, o in ((48, 48), (48, 96), (96, 128), (128, 128))])
        self.out = nn.Linear(128 + 24, n_out)

    def forward(self, x, nodes):
        h = self.stem(x.transpose(1, 2))
        for b, s in zip(self.blocks, self.skip):
            h = F.relu(b(h) + s(h))
        return self.out(torch.cat([h.mean(2), nodes.flatten(1)], 1))


def windows(X, rec, k, stats, noise=False):
    """Return z-scored windows and standardised (mean, SD) lead descriptors. X in mV (array on disk or tensor on DEV)."""
    if torch.is_tensor(X):
        x = X[torch.as_tensor(rec, device=X.device)[:, None], torch.as_tensor(k, device=X.device)[:, None] * 100 + torch.arange(200, device=X.device)]
    else:
        x = torch.from_numpy(np.stack([X[r, s * 100:s * 100 + 200] for r, s in zip(rec, k)]))
    if noise:
        x = x + 0.01 * torch.randn_like(x)                                  # sigma = 0.01 mV
    mu, sd = x.mean(1), x.std(1, correction=0)
    m0, m1, s0, s1 = (torch.as_tensor(v, dtype=x.dtype, device=x.device) for v in stats)
    nodes = torch.stack([(mu - m0) / m1, ((sd + 1e-3).log() - s0) / s1], -1)
    return (x - mu[:, None]) / (sd[:, None] + 1e-6), nodes


def node_stats(X, rec):
    W = [np.concatenate([f(X[r, k * 100:k * 100 + 200]) for r in np.array_split(rec, 50)]) for f in
         (lambda w: w.mean(1), lambda w: np.log(w.std(1) + 1e-3)) for k in (0, 4, 8)]
    mu, ls = np.stack(W[:3], 1), np.stack(W[3:], 1)
    return mu.mean((0, 1)), mu.std((0, 1)), ls.mean((0, 1)), ls.std((0, 1))


def predict(net, X, rec, stats, multi, ks=range(9), bs=64):
    net.eval(); P = 0
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=DEV == "cpu"):
        for k in ks:
            o = torch.cat([net(*windows(X, r, [k] * len(r), stats)).float() for r in np.array_split(rec, max(1, len(rec) // bs))])
            P = P + (o.sigmoid() if multi else o.softmax(1)).cpu().numpy()
    return P / len(ks)


def safe_job(a):
    """One failing configuration must not stop the others."""
    if time.time() > float(os.environ.get("DEADLINE", "inf")) and not os.path.exists(f"{a[1]}/{a[2]}__s{a[3]}.npz"):
        return f"FAILED {a[2]} s{a[3]}: not started, time limit"
    try:
        if DEV == "cuda" and torch.cuda.device_count() > 1:
            torch.cuda.set_device(current_process()._identity[0] % torch.cuda.device_count())
        return job(a)
    except Exception as e:
        return f"FAILED {a[2]} s{a[3]}: {e!r}"


def job(a):
    data, out, name, seed, hp = a
    f = f"{out}/{name}__s{seed}.npz"
    if os.path.exists(f):
        return f
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed); t0 = time.time()
    d = np.load(data); Y, n, split = d["Y"], d["n"], d["split"]
    X = np.load(data.replace(".npz", "_X.npy"), mmap_mode="r")
    multi = "multilabel" in name
    use = (n > 0) if multi else (n == 1)
    tr, va, te = (np.where(use & (split == s))[0] for s in range(3))
    y = torch.tensor(Y, dtype=torch.float32) if multi else torch.tensor(Y.argmax(1))
    stats = node_stats(X, tr); yd = y.to(DEV)
    if DEV == "cuda":
        X = torch.from_numpy(np.asarray(X)).to(DEV)
    freq = Y[tr].mean(0); w = torch.tensor(np.sqrt(1 / freq), dtype=torch.float32); w = (w / w.mean()).to(DEV)
    cfg = CONFIGS[name]
    net = CNN(5) if cfg is None else ECGNet(**{"dropout": hp["dropout"], "lead_pool": hp["lead_pool"], **cfg})
    net.to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=1e-4)
    steps = hp["epochs"] * int(np.ceil(len(tr) / hp["batch"]))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, hp["lr"], total_steps=steps, pct_start=0.15)
    best, state, hist = -1, None, []
    for ep in range(hp["epochs"]):
        net.train(); tot = 0
        for r in np.array_split(rng.permutation(tr), int(np.ceil(len(tr) / hp["batch"]))):
            x, nodes = windows(X, r, rng.integers(0, 9, len(r)), stats, True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=DEV == "cpu"):
                o = net(x, nodes)
            o = o.float()
            loss = F.binary_cross_entropy_with_logits(o, yd[r]) if multi else focal_ce(o, yd[r], w)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            tot += loss.item() * len(r)
        p = predict(net, X, va, stats, multi, ks=(0, 4, 8))
        s = roc_auc_score(Y[va], p) if multi else f1_score(y[va], p.argmax(1), average="macro")
        acc = np.nan if multi else (p.argmax(1) == y[va].numpy()).mean()
        hist.append((tot / len(tr), s, acc))
        print(f"{name} s{seed} ep{ep + 1} loss {tot / len(tr):.4f} val {s:.4f} acc {acc:.4f} {time.time() - t0:.0f}s", flush=True)
        if s > best:
            best, state = s, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    sc = getattr(getattr(net, "head", None), "scalars", None)
    np.savez(f, pv=predict(net, X, va, stats, multi), pe=predict(net, X, te, stats, multi), yv=Y[va], ye=Y[te], te=te, patient=d["patient"][te],
             hist=np.array(hist), params=n_params(net), scalars=np.ones(2) if sc is None else sc.detach().cpu().numpy(), secs=time.time() - t0)
    torch.save(dict(state={k: v.cpu() for k, v in state.items()}, stats=stats, cfg=cfg, hp=hp), f.replace(".npz", ".pt"))
    return f


if __name__ == "__main__":
    data, out, jobs = sys.argv[1:4]; workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    os.makedirs(out, exist_ok=True)
    hp = {**HP, **json.loads(os.environ.get("HP", "{}"))}
    J = [(data, out, j.split(":")[0], int(j.split(":")[1]), hp) for j in jobs.split(",")]
    with get_context("spawn").Pool(workers, maxtasksperchild=1) as P:
        for f in P.imap_unordered(safe_job, J, chunksize=1):
            print(f if f.startswith("FAILED") else f"saved {f}", flush=True)
