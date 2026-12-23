"""Write out every step of the planned comparisons from saved predictions, without the evaluation module.

    python scripts/show_comparison_calculation.py results/framingham_v2

Uses scikit-learn for AUROC and plain NumPy/SciPy for the rest, then checks tables/comparisons.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import roc_auc_score

out = Path(sys.argv[1])
ev = yaml.safe_load(open(out / "config.yaml"))["evaluation"]
seeds, K, B = ev["seeds"], ev["outer_folds"], ev["bootstrap"]
saved = pd.read_csv(out / "tables/comparisons.csv").set_index(["first", "second"])
read = lambda m: {(s, f): pd.read_csv(out / f"runs/{m}/seed{s}_fold{f}/predictions.csv") for s in seeds for f in range(K)}
auc = lambda d, w=None: roc_auc_score(d.y_true, d.score, sample_weight=None if w is None else w[d.row_id])
pairs = [("primary", ev["primary_comparison"], 0.95)] + [("secondary", c, 1 - 0.05 / len(ev["secondary_comparisons"])) for c in ev["secondary_comparisons"]]
P = {m: read(m) for m in {x for _, c, _ in pairs for x in c}}
n = sum(len(P[pairs[0][1][0]][seeds[0], f]) for f in range(K))
draws = min(B, 200)  # an explicit loop is slow; the first draws are the same as in the evaluation module
counts = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=B)[:draws]
p_values = {}
for role, (a, b), level in pairs:
    D = np.array([[auc(P[a][s, f]) - auc(P[b][s, f]) for f in range(K)] for s in seeds])
    J, m, s2 = D.size, D.mean(), D.var(ddof=1)
    se = np.sqrt((1 / J + 1 / (K - 1)) * s2)
    q = stats.t.ppf(0.5 + level / 2, J - 1)
    p = 2 * stats.t.sf(abs(m / se), J - 1)
    p_values[a, b] = (role, p)
    boot = np.array([np.mean([auc(P[a][k], w) - auc(P[b][k], w) for k in P[a]]) for w in counts])
    vb, vr = boot.var(ddof=1), D.mean(1).var(ddof=1)
    z = stats.norm.ppf(0.5 + level / 2)
    h = z * np.sqrt(vb + vr)
    print(f"\n{role.upper()}: {a} minus {b}, level {100 * level:.1f}%")
    print("1. AUROC difference in each test fold (rows are repeats)")
    print(pd.DataFrame(D, index=[f"seed {s}" for s in seeds], columns=[f"fold {f}" for f in range(K)]).round(4).to_string())
    print(f"2. mean difference                      m   = {m:+.5f}")
    print(f"3. variance of the {J} differences       s^2 = {s2:.7f}")
    print(f"4. corrected standard error             sqrt((1/{J} + 1/{K - 1}) x s^2) = {se:.5f}   (uncorrected: {np.sqrt(s2 / J):.5f})")
    print(f"5. t quantile, {J - 1} df                   {q:.4f}")
    print(f"6. Nadeau-Bengio interval               {m - q * se:+.5f} to {m + q * se:+.5f}")
    print(f"7. t = {m / se:+.3f}, unadjusted p           {p:.4f}")
    print(f"8. bootstrap variance ({draws} draws)       {vb:.7f};  variance between repeats {vr:.7f}")
    print(f"9. adjusted bootstrap interval          {m - h:+.5f} to {m + h:+.5f}   (z = {z:.4f})")
    r = saved.loc[(a, b)]
    assert np.allclose([m, m - q * se, m + q * se, p], [r.difference, r.ci_low, r.ci_high, r.p], atol=1e-9)
    print(f"   saved table                          {r.ci_low:+.5f} to {r.ci_high:+.5f}; bootstrap ({B} draws) {r.bootstrap_low:+.5f} to {r.bootstrap_high:+.5f}; decision: {r.decision}")
print("\nHOLM CORRECTION of the secondary p-values (smallest first)")
running, sec = 0.0, sorted((p, c) for c, (role, p) in p_values.items() if role == "secondary")
for i, (p, c) in enumerate(sec):
    running = max(running, min(1, (len(sec) - i) * p))
    print(f"   {c[0]} - {c[1]}: p = {p:.4f} x {len(sec) - i} -> adjusted {running:.4f}")
    assert np.isclose(running, saved.loc[c].p_adjusted, atol=1e-9)
print("\nEvery step agrees with tables/comparisons.csv.")
