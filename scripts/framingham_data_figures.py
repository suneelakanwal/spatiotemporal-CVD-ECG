"""Describe the cohort (no model is involved).

    python scripts/framingham_data_figures.py --data framingham.csv --out results/framingham_data
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd.data.framingham import load  # noqa: E402
from cvd.figures import BLUE, plt, save  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
ds = yaml.safe_load(open(ROOT / "configs/framingham.yaml"))["dataset"]
X, y, info = load(a.data, ds)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

miss = X.isna().sum()
miss = miss[miss > 0].sort_values()
fig, ax = plt.subplots()
ax.barh(miss.index, 100 * miss / len(X), color=BLUE, height=0.6)
for i, n in enumerate(miss):
    ax.text(100 * n / len(X) + 0.15, i, f"{n}", va="center", fontsize=16)
ax.set(xlabel="Patients with a missing value (%)", xlim=(0, 10.5))
ax.tick_params(axis="y", length=0)
save(fig, out, "missing_values")

groups = {"All patients": np.ones(len(X), bool), "Age 32 to 44": X.age < 45, "Age 45 to 54": X.age.between(45, 54),
          "Age 55 to 70": X.age >= 55, "Men": X.male == 1, "Women": X.male == 0, "Current smoker": X.currentSmoker == 1,
          "Hypertension": X.prevalentHyp == 1, "BP medication": X.BPMeds == 1, "Diabetes": X.diabetes == 1,
          "Prior stroke": X.prevalentStroke == 1}
rows, z = [], 1.959964
for g, m in groups.items():
    n, e = int(np.sum(m)), int(y[np.asarray(m)].sum())
    p, c = e / n, 1 + z**2 / n
    mid, half = (p + z**2 / (2 * n)) / c, z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / c
    rows.append({"group": g, "patients": n, "chd": e, "rate": p, "ci_low": mid - half, "ci_high": mid + half})
t = pd.DataFrame(rows)
t.to_csv(out / "chd_rate_by_group.csv", index=False)
fig, ax = plt.subplots()
yy = np.arange(len(t))[::-1]
ax.axvline(100 * y.mean(), color="#898781", lw=1.5, ls="--")
ax.hlines(yy, 100 * t.ci_low, 100 * t.ci_high, color=BLUE, lw=2.5)
ax.plot(100 * t.rate, yy, "o", color=BLUE, ms=10)
ax.set_yticks(yy, [f"{r.group} ({r.patients:,})" for r in t.itertuples()])
ax.set(xlabel="10-year CHD (%), 95% CI", xlim=(0, 70))
ax.tick_params(axis="y", length=0)
save(fig, out, "chd_rate_by_group")
print(t.round(3).to_string(index=False))
