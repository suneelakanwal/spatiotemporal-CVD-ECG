"""Time the real training loop of every PTB-XL model on ARTIFICIAL recordings, and check that a GPU run can be repeated.

    python scripts/time_ptbxl_training.py            all models, repeatability, then 2 and 3 runs at the same time
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from make_artificial_ptbxl import make  # noqa: E402
from cvd.training import ptbxl as tr  # noqa: E402

WINDOWS, SINGLE = 156_754, 116_613                 # training windows of the main task; upper limit for the five-class task (9 x 12,957)
CFG = yaml.safe_load(open(ROOT / "configs/ptbxl_manuscript.yaml"))
CFG["dataset"]["verify"] = False


def run(data, name, folder, epochs):
    """(hours for 50 epochs of the real size, weights). The first epoch warms up and is not counted."""
    t = {**CFG["training"], **CFG["models"][name].get("training", {}), "max_epochs": epochs, "patience": None}
    Path(folder).mkdir(parents=True, exist_ok=True)
    model, _, _, history = tr.fit_network(CFG["models"][name], t, 201, data["train"], data["validation"], Path(folder), "timing")
    single = CFG["models"][name].get("task") == "single_label"
    n = len(tr.for_task(data["train"], CFG["models"][name])[0])
    seconds = min(h[3] for h in history[1:])
    return seconds / n * (SINGLE if single else WINDOWS) * 50 / 3600, model.net.state_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", type=int, default=800)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--models", nargs="*", default=[m for m in CFG["models"] if CFG["models"][m]["network"] != "logreg"])
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        sys.exit("No GPU. Choose Runtime > Change runtime type > T4 GPU.")
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    if a.worker:
        data, _ = tr.load(a.worker, CFG, ["train", "validation"], a.device)
        with tempfile.TemporaryDirectory() as d:
            print(json.dumps(run(data, a.models[0], d, 4)[0]))
        return
    print("GPU:", torch.cuda.get_device_name() if a.device == "cuda" else "none", "| PyTorch", torch.__version__, flush=True)
    with tempfile.TemporaryDirectory() as d:
        make(f"{d}/data", a.recordings, a.recordings // 8, 20)
        data, _ = tr.load(f"{d}/data", CFG, ["train", "validation"], a.device)
        total = 0
        for m in a.models:
            hours, weights = run(data, m, f"{d}/{m}", 3)
            total += 5 * hours
            print(f"{m:13s} one run of 50 epochs: {hours:5.2f} h", flush=True)
            if m == a.models[0]:
                again = run(data, m, f"{d}/again", 3)[1]
                gap = max(float((weights[k].float() - again[k].float()).abs().max()) for k in weights)
                print(f"{'':13s} same seed twice: {'identical weights' if gap == 0 else f'largest difference between weights {gap:.1e}'}", flush=True)
        print(f"All models x 5 seeds, one after another: {total:.0f} h at most", flush=True)
        if a.device == "cuda":
            print(f"Peak GPU memory in this test: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        del data
        for n in (2, 3) if a.device == "cuda" else (2,):
            c = [sys.executable, __file__, "--worker", f"{d}/data", "--device", a.device, "--models", a.models[0]]
            jobs = [subprocess.Popen(c, stdout=subprocess.PIPE, text=True) for _ in range(n)]
            out = [j.communicate()[0] for j in jobs]
            if any(j.returncode for j in jobs):
                print(f"{n} runs at the same time: failed")
                break
            slow = max(json.loads(o.strip().splitlines()[-1]) for o in out)
            print(f"{n} runs of {a.models[0]} at the same time: {slow:.2f} h each, so {slow / n:.2f} h per run", flush=True)


if __name__ == "__main__":
    main()
