"""GPU run of all PTB-XL experiments (Google Colab). Downloads the public data, trains, and packs the results.
usage: python colab_ptbxl.py STAGE   with STAGE = data | pilot | main | pack
Every finished job is cached in WORK, so a stage can be repeated after a disconnect."""
import json, os, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
WORK = os.environ.get("WORK", "/content/work"); HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/"
DATA, NPZ = f"{WORK}/ptbxl", f"{WORK}/ptbxl100.npz"
SEEDS = (42, 123, 2025)
CONFIGS = ("proposed", "fixed_scalars", "config3", "config4", "config1", "config2", "no_attention", "gat_only", "bilstm_only", "mean_pool", "cnn", "multilabel", "cnn_multilabel")


def get(f):
    p = f"{DATA}/{f}"
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        for k in range(5):
            try:
                urllib.request.urlretrieve(URL + f, p + ".part"); os.replace(p + ".part", p); break
            except OSError:
                if k == 4: raise


def run(*a, **env): subprocess.run([sys.executable, *map(str, a)], cwd=HERE, check=True, env={**os.environ, **env})


stage = sys.argv[1]
if stage == "data" and not os.path.exists(NPZ):
    import csv
    for f in ("ptbxl_database.csv", "scp_statements.csv"): get(f)
    rec = [r["filename_lr"] for r in csv.DictReader(open(f"{DATA}/ptbxl_database.csv"))]
    with ThreadPoolExecutor(64) as P: list(P.map(get, [r + e for r in rec for e in (".hea", ".dat")]))
    run("prepare_ptbxl.py", DATA, NPZ)
elif stage == "pilot":
    run("pilot_ptbxl.py", NPZ, f"{WORK}/pilot", os.environ.get("WORKERS", 2), os.environ["EPOCHS"])
elif stage == "main":           # settings = the pilot run with the best macro-F1 on fold 9; the test fold is not consulted
    import numpy as np
    R = {t: np.load(f"{WORK}/pilot/{t}/proposed__s42.npz")["hist"] for t in ("lr3e-3_mean", "lr3e-3_lead", "lr1e-3_lead", "lr1e-3_mean")}
    for t, h in R.items(): print(f"pilot {t}: best val macro-F1 {h[:, 1].max():.4f} at epoch {h[:, 1].argmax() + 1}/{len(h)}")
    t = max(R, key=lambda t: R[t][:, 1].max())
    hp = dict(lr=float(t.split("_")[0][2:]), lead_pool=t.endswith("lead"), epochs=len(R[t])); print("selected", hp, flush=True)
    json.dump(dict(hp=hp, pilot={k: h.tolist() for k, h in R.items()}), open(f"{WORK}/pilot/selected.json", "w"))
    run("run_ptbxl.py", NPZ, f"{WORK}/ptb", ",".join(f"{c}:{s}" for s in SEEDS for c in CONFIGS), os.environ.get("WORKERS", 4), HP=json.dumps(hp))
elif stage == "pack":
    subprocess.run(["tar", "czf", f"{WORK}/ptbxl_results.tgz", "-C", WORK, "ptb", "pilot"], check=True); print(os.path.getsize(f"{WORK}/ptbxl_results.tgz") / 1e6, "MB")
