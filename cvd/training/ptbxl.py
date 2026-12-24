"""PTB-XL: training on folds 1-8, selection on fold 9, one locked evaluation on fold 10.

train()  receives the training and validation folds only. It stops early, calibrates and sets thresholds on fold 9.
         Its state is saved after every epoch, so an interrupted run continues and gives the same result.
test()   needs a frozen protocol and a manifest of every selection. It scores fold 10 once.
"""
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F

from cvd import protocol
from cvd.data import ptbxl
from cvd.models.ecg_baselines import ECGTransformer, ResNet1dWang
from cvd.models.gat_bilstm import ConvBiLSTM, PTBXLNet, focal_bce
from cvd.training.framingham import choose_thresholds, environment, fit_calibration, run_dir, write_json

FOLD = 10                                                 # the test fold; also part of every run's folder name
TARGETS = (*ptbxl.CLASSES, "NORM_ONLY")                   # five classes and the screening view, scored with the NORM output


def folder_of(out, name, seed):
    return run_dir(out, name, seed, FOLD)


def run_hash(cfg, name):
    return protocol.sha({k: cfg[k] for k in ("dataset", "preprocessing", "training", "robustness")} | {
        "model": cfg["models"][name], "targets": [cfg["evaluation"][k] for k in ("target_sensitivity", "target_specificity")]})


# ---------------------------------------------------------------- data

class Part:
    """One part of the data: filtered recordings in mV, usable windows, labels. Windows are cut when they are needed."""

    def __init__(self, raw_mv, Y, ids, patients, known, device="cpu"):
        n = len(raw_mv)
        filtered, keep = np.empty(raw_mv.shape, np.float32), []
        for i in range(0, n, 500):
            x = np.asarray(raw_mv[i:i + 500], float)
            keep.append(ptbxl.usable_windows(ptbxl.windows(x)))
            filtered[i:i + 500] = ptbxl.bandpass(x)
        self.keep = np.concatenate(keep)
        self.recording, start = np.nonzero(self.keep)                       # position of the recording, for every window
        self.Y, self.ids, self.patients, self.known = Y, np.asarray(ids), np.asarray(patients), known
        self.x = torch.tensor(filtered, device=device)
        self.rec, self.start = torch.tensor(self.recording, device=device), torch.tensor(start * ptbxl.STRIDE, device=device)
        self.steps = torch.arange(ptbxl.WINDOW, device=device)

    def windows(self, index, x=None):
        """[batch, 200, leads] filtered, in mV."""
        return (self.x if x is None else x)[self.rec[index][:, None], self.start[index][:, None] + self.steps]

    def only(self, use):
        """The same part with some recordings only (secondary task)."""
        new, rows = copy.copy(self), np.flatnonzero(use)
        for k in ("Y", "ids", "patients", "known", "keep"):
            setattr(new, k, getattr(self, k)[rows])
        new.recording, start = np.nonzero(new.keep)
        device = self.x.device
        new.rec = torch.tensor(rows[new.recording], device=device)
        new.start = torch.tensor(start * ptbxl.STRIDE, device=device)
        return new

    def __len__(self):
        return len(self.recording)


def load(folder, cfg, parts, device="cpu", lock=None):
    """{part: Part}. The test fold is not even read from disk without a valid lock file."""
    if set(parts) - {"train", "validation", "test"}:
        raise ValueError(parts)
    if "test" in parts:
        protocol.require_frozen(cfg, lock)
    verify = cfg["dataset"]["verify"]
    db, mapping = ptbxl.tables(folder, verify)
    signals = np.load(Path(folder) / "signals_100hz.npy", mmap_mode="r")
    if signals.shape != (len(db), 1000, 12) or signals.dtype != np.int16:
        raise ValueError(f"unexpected signal array {signals.shape} {signals.dtype}")
    rows, Y, known = ptbxl.split(db), ptbxl.superclasses(db, mapping), ptbxl.superclasses(db, mapping, min_likelihood=1)
    out = {p: Part(signals[rows[p]] / 1000, Y[rows[p]], db.index[rows[p]], db.patient_id.iloc[rows[p]].astype(int), known[rows[p]], device) for p in parts}
    h = hashlib.sha256()
    for f in (*ptbxl.SHA256, "signals_100hz.npy"):
        with open(Path(folder) / f, "rb") as g:
            h.update(hashlib.file_digest(g, "sha256").digest())
    return out, h.hexdigest()


def for_task(part, spec):
    if spec.get("task", "multi_label") == "multi_label":
        return part, torch.tensor(part.Y, dtype=torch.float, device=part.x.device)
    part = part.only(ptbxl.single_label(part.Y) >= 0)
    return part, torch.tensor(ptbxl.single_label(part.Y), device=part.x.device)


def network_inputs(filtered, noise=None):
    """The same calculation as cvd.data.ptbxl.network_inputs, on the GPU. noise: None, or numbers with the shape of the input."""
    if noise is not None:
        filtered = filtered + ptbxl.NOISE * noise
    mean, sd = filtered.mean(-2), filtered.std(-2, unbiased=False)
    z = (filtered - mean[..., None, :]) / torch.where(sd > 1e-6, sd, torch.ones_like(sd))[..., None, :]
    return z, torch.stack([mean, sd], -1)


# ---------------------------------------------------------------- models

class Classifier:
    """A network with its lead-feature scaling. Returns logits for windows."""

    def __init__(self, spec, seed, device):
        torch.manual_seed(seed)
        n, kind = 5, spec["network"]
        self.spec, self.graph_inputs = spec, kind == "gat_bilstm"
        self.net = {"gat_bilstm": lambda: PTBXLNet(n, **spec.get("options", {})), "resnet1d_wang": lambda: ResNet1dWang(n),
                    "conv_bilstm": lambda: ConvBiLSTM(12, n), "transformer": lambda: ECGTransformer(n)}[kind]().to(device)
        self.centre, self.scale = None, None

    def fit_scaler(self, part, chunk=4096):
        """Centre and scale of the lead features, from the training windows."""
        if self.spec.get("lead_features") == "after_zscore":                # the manuscript's order: always 0 and 1, nothing to scale
            self.centre, self.scale = torch.zeros(2, device=part.x.device), torch.ones(2, device=part.x.device)
            return
        f = torch.cat([network_inputs(part.windows(i))[1] for i in torch.arange(len(part), device=part.x.device).split(chunk)])
        s = ptbxl.LeadScaler().fit(f.cpu().numpy())
        self.centre, self.scale = (torch.tensor(v, dtype=torch.float, device=part.x.device) for v in (s.centre_, s.scale_))

    def __call__(self, filtered, noise=None):
        z, leads = network_inputs(filtered, noise)
        if not self.graph_inputs:
            return self.net(z)
        if self.spec.get("lead_features") == "after_zscore":
            leads = torch.stack([z.mean(-2), z.std(-2, unbiased=False)], -1)
        return self.net(z, (leads - self.centre) / self.scale)[0]


class LeadStatistics:
    """Logistic regression on the mean and SD of the 12 leads: what do these 24 numbers contain without any network?"""

    def fit(self, part, y):
        x = self._x(part)
        self.centre, self.scale = x.mean(0), x.std(0)
        self.models = [LogisticRegression(max_iter=2000).fit((x - self.centre) / self.scale, y[part.recording, c]) for c in range(5)]
        return self

    def _x(self, part, x=None, chunk=4096):
        i = torch.arange(len(part), device=part.x.device)
        return torch.cat([network_inputs(part.windows(j, x))[1].flatten(1) for j in i.split(chunk)]).double().cpu().numpy()

    def probabilities(self, part, x=None):
        X = (self._x(part, x) - self.centre) / self.scale
        return np.stack([m.predict_proba(X)[:, 1] for m in self.models], 1)


def loss_function(spec):
    if spec.get("task") == "single_label":
        return F.cross_entropy
    return {"focal_bce": focal_bce, "bce": F.binary_cross_entropy_with_logits}[spec["loss"]]


@torch.no_grad()
def window_logits(model, part, x=None, chunk=512):
    model.net.eval()
    return torch.cat([model(part.windows(i, x)) for i in torch.arange(len(part), device=part.x.device).split(chunk)])


def recording_probabilities(model, part, spec, x=None):
    """Mean probability over the windows of each recording: one row per recording, in the order of part.ids."""
    if isinstance(model, LeadStatistics):
        p = model.probabilities(part, x)
    else:
        logits = window_logits(model, part, x).double()
        p = (logits.softmax(1) if spec.get("task") == "single_label" else logits.sigmoid()).cpu().numpy()
    who, p = ptbxl.per_recording(p, part.recording)
    if not np.array_equal(who, np.arange(len(part.ids))) or not np.isfinite(p).all():
        raise RuntimeError("a recording has no finite prediction")
    return p


# ---------------------------------------------------------------- step 1: training and selection

def _random_state(device, order, noise):
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if device == "cuda" else None,
            "order": order.get_state(), "noise": noise.get_state()}


def _save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit_network(spec, t, seed, train, validation, folder, stamp):
    """Trains one network and leaves the weights of the best validation epoch in it. Continues from folder/state.pt if present."""
    device = str(train.x.device).split(":")[0]
    model = Classifier(spec, seed, device)
    (part, y), (vpart, vy) = for_task(train, spec), for_task(validation, spec)
    model.fit_scaler(part)
    loss_of, w, vw = loss_function(spec), y[torch.tensor(part.recording, device=device)], vy[torch.tensor(vpart.recording, device=device)]
    opt = torch.optim.AdamW(model.net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    per_epoch = -(-len(part) // t["batch"])
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, t["lr"], total_steps=per_epoch * t["max_epochs"], pct_start=0.3) if t["one_cycle"] else None
    order, noise = torch.Generator().manual_seed(seed), torch.Generator(device).manual_seed(seed + 10_000)
    epoch, best, history = 0, {"loss": np.inf, "epoch": 0, "net": None}, []
    state = folder / "state.pt"
    if state.exists():
        s = torch.load(state, map_location=device, weights_only=False)
        if s["stamp"] != stamp:
            raise RuntimeError(f"{state} was made with another configuration, code or data")
        model.net.load_state_dict(s["net"])
        opt.load_state_dict(s["opt"])
        if schedule:
            schedule.load_state_dict(s["schedule"])
        epoch, best, history = s["epoch"], s["best"], s["history"]
        torch.set_rng_state(s["random"]["cpu"].cpu())
        order.set_state(s["random"]["order"].cpu())
        noise.set_state(s["random"]["noise"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state(s["random"]["cuda"].cpu())
    while epoch < t["max_epochs"] and (t["patience"] is None or epoch - best["epoch"] < t["patience"]):
        epoch, t0, total = epoch + 1, time.time(), torch.zeros((), device=device)
        model.net.train()
        for i in torch.randperm(len(part), generator=order).split(t["batch"]):
            i = i.to(device)
            x = part.windows(i)
            opt.zero_grad()
            loss = loss_of(model(x, torch.randn(x.shape, generator=noise, device=device)), w[i])
            loss.backward()
            opt.step()
            if schedule:
                schedule.step()
            total += loss.detach() * len(i)
        v = loss_of(window_logits(model, vpart), vw).item()
        if not np.isfinite(total.item() + v):
            raise RuntimeError(f"loss is not finite in epoch {epoch}")
        history.append((epoch, total.item() / len(part), v, round(time.time() - t0, 2)))
        if v < best["loss"]:
            best = {"loss": v, "epoch": epoch, "net": copy.deepcopy(model.net.state_dict())}
        _save({"stamp": stamp, "net": model.net.state_dict(), "opt": opt.state_dict(), "schedule": schedule and schedule.state_dict(), "epoch": epoch,
               "best": best, "history": history, "random": _random_state(device, order, noise)}, state)
    model.net.load_state_dict(best["net"])
    return model, vpart, best["epoch"], history


def targets(part):
    return np.column_stack([part.Y, ptbxl.normal(part.Y)])


def log_odds(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def with_screening(p):
    """Sixth column: the NORM output again, used to separate 'NORM only' from every other recording."""
    return np.column_stack([p, p[:, 0]])


def train(cfg, name, seed, data, data_sha, out):
    if set(data) != {"train", "validation"}:
        raise PermissionError("training receives the training and validation folds, and nothing else")
    folder, stamp = folder_of(out, name, seed), [run_hash(cfg, name), data_sha, protocol.code_hash()]
    done = folder / "selection.json"
    if done.exists():
        old = json.loads(done.read_text())
        if [old["run_hash"], old["data_sha256"], old["environment"]["code_sha256"]] != stamp:
            raise RuntimeError(f"{folder} was made with another configuration, code or data; use a new output folder")
        return "skipped"
    folder.mkdir(parents=True, exist_ok=True)
    spec, t0 = cfg["models"][name], time.time()
    t = {**cfg["training"], **spec.get("training", {})}
    epochs, history, n = None, [], None
    if spec["network"] == "logreg":
        model, part = LeadStatistics().fit(data["train"], data["train"].Y), data["validation"]
        joblib.dump(model, folder / "model.joblib")
        checkpoint = folder / "model.joblib"
    else:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
        model, part, epochs, history = fit_network(spec, t, seed, data["train"], data["validation"], folder, stamp)
        checkpoint, n = folder / "model.pt", sum(p.numel() for p in model.net.parameters())
        _save({"net": model.net.state_dict(), "centre": model.centre, "scale": model.scale}, checkpoint)
        pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss", "seconds"]).to_csv(folder / "history.csv", index=False)
    p = recording_probabilities(model, part, spec)
    record = {"calibration": None, "thresholds": None}
    if spec.get("task", "multi_label") == "multi_label":
        T, s = targets(part), log_odds(with_screening(p))
        record["calibration"] = [fit_calibration(T[:, c], s[:, c]) for c in range(6)]
        q = calibrated(s, record["calibration"])
        record["thresholds"] = [choose_thresholds(T[:, c], q[:, c], cfg["evaluation"]) for c in range(6)]
    pd.DataFrame(p, columns=[f"raw_{c}" for c in ptbxl.CLASSES]).assign(ecg_id=part.ids).to_csv(folder / "validation_predictions.csv", index=False)
    write_json(done, {"model": name, "seed": seed, "run_hash": stamp[0], "data_sha256": data_sha, "epochs": epochs, "epochs_run": len(history) or None,
                      "n_parameters": n, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), **record,
                      "seconds": round(sum(h[3] for h in history) or time.time() - t0, 1), "environment": environment() | {
                          "device": torch.cuda.get_device_name() if part.x.is_cuda else "cpu"}})
    (folder / "state.pt").unlink(missing_ok=True)
    return "ran"


def calibrated(s, calibration):
    a, b = np.array(calibration).T
    return 1 / (1 + np.exp(-(a * s + b)))


# ---------------------------------------------------------------- step 2: the test fold

def perturbations(part, cfg, seed):
    """Degraded copies of the test signals, the same for every model."""
    g = torch.Generator().manual_seed(seed)
    for sd in cfg["robustness"]["noise_mv"]:
        yield f"noise_{sd}", part.x + sd * torch.randn(part.x.shape, generator=g).to(part.x.device)
    for k in cfg["robustness"]["missing_leads"]:
        lost = torch.rand(len(part.x), 12, generator=g).argsort(1) < k
        yield f"missing_leads_{k}", part.x.masked_fill(lost[:, None].to(part.x.device), 0)


def restore(spec, seed, folder, device):
    if spec["network"] == "logreg":
        return joblib.load(folder / "model.joblib")
    model, ck = Classifier(spec, seed, device), torch.load(folder / "model.pt", map_location=device, weights_only=True)
    model.net.load_state_dict(ck["net"])
    model.centre, model.scale = ck["centre"], ck["scale"]
    return model


def test(cfg, name, seed, part, data_sha, out, lock):
    frozen = protocol.require_frozen(cfg, lock)
    folder, key, manifest = folder_of(out, name, seed), f"{name}/seed{seed}_fold{FOLD}", Path(out) / "selections.json"
    if not manifest.exists():
        raise PermissionError("selections are not frozen")
    raw = (folder / "selection.json").read_bytes()
    if json.loads(manifest.read_text()).get(key) != hashlib.sha256(raw).hexdigest():
        raise PermissionError(f"{key}: selection differs from the frozen one")
    sel, spec = json.loads(raw), cfg["models"][name]
    if (sel["run_hash"], sel["data_sha256"]) != (run_hash(cfg, name), data_sha):
        raise PermissionError(f"{key}: selection belongs to another configuration or data")
    checkpoint = folder / ("model.joblib" if spec["network"] == "logreg" else "model.pt")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != sel["checkpoint_sha256"]:
        raise PermissionError(f"{key}: the trained model differs from the selected one")
    if (folder / "run.json").exists():
        return "skipped"
    model, t0 = restore(spec, seed, folder, str(part.x.device)), time.time()
    task = spec.get("task", "multi_label")
    part = part if task == "multi_label" else for_task(part, spec)[0]
    p = recording_probabilities(model, part, spec)
    seconds = time.time() - t0
    d = pd.DataFrame({"ecg_id": part.ids, "patient_id": part.patients})
    if task == "multi_label":
        T, s = targets(part), log_odds(with_screening(p))
        q = calibrated(s, sel["calibration"])
        for c, k in enumerate(TARGETS):
            d[f"y_{k}"], d[f"score_{k}"], d[f"prob_{k}"] = T[:, c], s[:, c], q[:, c]
            for point, cut in sel["thresholds"][c].items():
                d[f"flag_{point}_{k}"] = (q[:, c] >= cut).astype(int)
        for c, k in enumerate(ptbxl.CLASSES):
            d[f"known_{k}"] = part.known[:, c]                           # labels without likelihood-0 codes, for a sensitivity analysis
        if name in cfg["robustness"]["models"]:
            r = {k: recording_probabilities(model, part, spec, x) for k, x in perturbations(part, cfg, FOLD)}
            np.savez(folder / "robustness.npz", **r)
    else:
        d["y"], d["predicted"] = ptbxl.single_label(part.Y), p.argmax(1)
        for c, k in enumerate(ptbxl.CLASSES):
            d[f"prob_{k}"] = p[:, c]
    d.to_csv(folder / "predictions.csv", index=False)
    write_json(folder / "run.json", {"model": name, "seed": seed, "selection_sha256": hashlib.sha256(raw).hexdigest(), "data_sha256": data_sha,
                                     "data_verified": cfg["dataset"]["verify"], "protocol": frozen, "n_parameters": sel["n_parameters"], "epochs": sel["epochs"],
                                     "training_seconds": sel["seconds"], "predict_ms_per_recording": round(1000 * seconds / len(d), 3), "environment": environment()})
    return "ran"
