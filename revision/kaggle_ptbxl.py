"""Complete PTB-XL run as one Kaggle background job (Save & Run All, GPU T4 x2, internet on): data, second pilot, all configurations.
Results are written to /kaggle/working as they finish, and no new training starts after 10.5 h, so that the session ends normally
and its output is kept. The second pilot extends the first one (colab_ptbxl.py pilot) and also uses folds 1-9 only.
usage: python kaggle_ptbxl.py"""
import json, os, subprocess, sys, time
os.environ["WORK"] = "/tmp/work"; os.environ["DEADLINE"] = str(time.time() + 10.5 * 3600)
from multiprocessing import get_context
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = "/kaggle/working"; NPZ = "/tmp/work/ptbxl100.npz"
SEEDS = (42, 123, 2025)
CONFIGS = ("proposed", "multilabel", "cnn", "cnn_multilabel", "fixed_scalars", "config3", "config4", "config1", "config2", "no_attention", "gat_only", "bilstm_only", "mean_pool")
# first pilot (30 epochs, seed 42): best macro-F1 on fold 9
PILOT1 = {"lr3e-3_mean": (0.6927, dict(lr=3e-3, lead_pool=False)), "lr3e-3_lead": (0.7107, dict(lr=3e-3)), "lr1e-3_lead": (0.6965, dict(lr=1e-3)), "lr1e-3_mean": (0.6795, dict(lr=1e-3, lead_pool=False))}
BASE = dict(lr=3e-3, epochs=30, batch=32, dropout=0.3, lead_pool=True)
PILOT2 = {"60ep": dict(epochs=60), "60ep_drop0.1": dict(epochs=60, dropout=0.1), "60ep_lr5e-3": dict(epochs=60, lr=5e-3), "60ep_batch64": dict(epochs=60, batch=64)}


def run(*a, **env): subprocess.run([sys.executable, "-W", "ignore", *map(str, a)], cwd=HERE, check=True, env={**os.environ, **env})


if __name__ == "__main__":
    from run_ptbxl import safe_job
    os.makedirs(f"{OUT}/ptb", exist_ok=True); os.makedirs("/tmp/work", exist_ok=True)
    run("colab_ptbxl.py", "data")
    J = [(NPZ, f"{OUT}/pilot/{t}", "proposed", 42, {**BASE, **h}) for t, h in PILOT2.items()]
    for j in J: os.makedirs(j[1], exist_ok=True)
    with get_context("spawn").Pool(4, maxtasksperchild=1) as P:
        print(list(P.imap_unordered(safe_job, J, chunksize=1)), flush=True)
    R = {t: (v, {**BASE, **h}) for t, (v, h) in PILOT1.items()}
    for t, h in PILOT2.items():
        f = f"{OUT}/pilot/{t}/proposed__s42.npz"
        if os.path.exists(f): R[t] = (float(np.load(f)["hist"][:, 1].max()), {**BASE, **h})
    t = max(R, key=lambda t: R[t][0]); print("pilot", {k: round(v[0], 4) for k, v in R.items()}, "selected", t, R[t][1], flush=True)
    json.dump(dict(selected=t, hp=R[t][1], pilot=R), open(f"{OUT}/pilot/selected.json", "w"))
    run("run_ptbxl.py", NPZ, f"{OUT}/ptb", ",".join(f"{c}:{s}" for s in SEEDS for c in CONFIGS), 6, HP=json.dumps(R[t][1]))
    subprocess.run(["tar", "czf", f"{OUT}/ptbxl_results.tgz", "-C", OUT, "ptb", "pilot"], check=True); print("all done", flush=True)
