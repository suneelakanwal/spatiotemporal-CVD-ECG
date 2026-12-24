"""Single-thread CPU latency of both models, batch 1 and batch 128. usage: python benchmark.py OUT.json (idle machine)"""
import json, platform, sys, time
import numpy as np, torch
from models import ECGNet, FraminghamNet, n_params
from run_framingham import Graph
torch.set_num_threads(1); rng = np.random.default_rng(0)


def clock(fn, n, warm=10):
    for _ in range(warm): fn()
    t = []
    for _ in range(n):
        a = time.perf_counter(); fn(); t.append((time.perf_counter() - a) * 1e3)
    return dict(mean=float(np.mean(t)), sd=float(np.std(t)), p95=float(np.percentile(t, 95)))


res = {"cpu": platform.processor() or platform.machine(), "torch": torch.__version__}
with torch.no_grad():
    m = FraminghamNet().eval(); Xt, Xq = rng.normal(size=(4888, 15)), rng.normal(size=(848, 15))      # size of one training fold after SMOTE
    G = Graph(Xt, Xq, 5); X = torch.tensor(np.vstack([Xt, Xq]), dtype=torch.float32)
    res["framingham"] = dict(params=n_params(m), one=clock(lambda: m(X, torch.tensor([4900]), G), 300), batch=clock(lambda: m(X, torch.arange(4888, 5016), G), 40))
    e = ECGNet(lead_pool=True).eval(); x, nd = torch.randn(128, 200, 12), torch.randn(128, 12, 2)
    res["ptbxl"] = dict(params=n_params(e), one=clock(lambda: e(x[:1], nd[:1]), 300), record=clock(lambda: e(x[:9], nd[:9]), 100), batch=clock(lambda: e(x, nd), 20, 2))
json.dump(res, open(sys.argv[1], "w"), indent=1); print(json.dumps(res, indent=1))
