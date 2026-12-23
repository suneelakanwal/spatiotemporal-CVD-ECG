"""Every reported number is computed here from the saved predictions.csv files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score


def expected_calibration_error(y, p, bins=10):
    """Equal-count bins."""
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    return float(sum(len(g) * abs(y[g].mean() - p[g].mean()) for g in groups) / len(y))


def fold_metrics(d):
    y, p = d.y_true.to_numpy(), d.prob.to_numpy()
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, d.y_pred, labels=[0, 1]).ravel())
    div = lambda a, b: a / b if b else 0.0
    sens, spec, prec = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp)
    return {"auroc": roc_auc_score(y, d.score), "auprc": average_precision_score(y, d.score),
            "brier": brier_score_loss(y, p), "ece": expected_calibration_error(y, p),
            "sensitivity": sens, "specificity": spec, "precision": prec,
            "f1": div(2 * tp, 2 * tp + fp + fn), "balanced_accuracy": (sens + spec) / 2,
            "accuracy": (tp + tn) / len(d), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def corrected_t(diff, folds):
    """Nadeau-Bengio test for repeated k-fold CV, whose folds share training patients."""
    n, m = len(diff), diff.mean()
    se = np.sqrt((1 / n + 1 / (folds - 1)) * diff.var(ddof=1))
    if se == 0:
        return m, m, m, 1.0 if m == 0 else 0.0
    q = stats.t.ppf(0.975, n - 1) * se
    return m, m - q, m + q, 2 * stats.t.sf(abs(m / se), n - 1)


def holm(p):
    p = np.asarray(p, float)
    order, out, running = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def bootstrap_auroc(preds, n_patients, n_boot, seed=0):
    """Patients are resampled; each draw gives the mean AUROC over all seed-fold runs of a model.

    The same draws are used for every model. This reflects sampling of patients, with models held fixed.
    """
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_patients, np.full(n_patients, 1 / n_patients), size=n_boot).astype(np.float32)
    out = {}
    for name, runs in preds.items():
        total = np.zeros(n_boot)
        for d in runs:
            y, s, w = d.y_true.to_numpy(), d.score.to_numpy(), counts[:, d.row_id.to_numpy()]
            a, b = s[y == 1][:, None], s[y == 0][None]
            wins = ((a > b) + 0.5 * (a == b)).astype(np.float32)
            wp, wn = w[:, y == 1], w[:, y == 0]
            total += ((wp @ wins) * wn).sum(1) / (wp.sum(1) * wn.sum(1))
        out[name] = total / len(runs)
    return out


def report(cfg, out, seeds, models):
    out, ev = Path(out), cfg["evaluation"]
    rows, preds, hashes, verified = [], {}, set(), True
    for name in models:
        preds[name] = []
        for s in seeds:
            seen = []
            for f in range(ev["outer_folds"]):
                run = out / "runs" / name / f"seed{s}_fold{f}"
                if not (run / "run.json").exists():
                    raise FileNotFoundError(f"unfinished run: {run}")
                meta, d = json.loads((run / "run.json").read_text()), pd.read_csv(run / "predictions.csv")
                hashes.add(meta["data_sha256"])
                verified &= meta["data_verified"]
                rows.append({"model": name, "seed": s, "fold": f, **fold_metrics(d)})
                preds[name].append(d)
                seen.append(d.row_id)
            seen = pd.concat(seen)
            n = len(seen)
            if seen.nunique() != n or seen.max() != n - 1:
                raise RuntimeError(f"{name} seed {s}: each patient must be tested exactly once")
    if len(hashes) != 1:
        raise RuntimeError("runs were made from different data files")

    per_fold = pd.DataFrame(rows)
    boot = bootstrap_auroc(preds, n, ev["bootstrap"])
    metrics = [c for c in per_fold if c not in ("model", "seed", "fold", "tn", "fp", "fn", "tp")]
    g = per_fold.groupby("model", sort=False)
    summary = g[metrics].mean().add_suffix("_mean").join(g[metrics].std().add_suffix("_sd"))
    summary["auroc_ci_low"] = [np.percentile(boot[m], 2.5) for m in summary.index]
    summary["auroc_ci_high"] = [np.percentile(boot[m], 97.5) for m in summary.index]
    # Summed over folds, then averaged over seeds: one cohort's worth of patients.
    confusion = g[["tn", "fp", "fn", "tp"]].sum() / len(seeds)

    auc = per_fold.pivot(index=["seed", "fold"], columns="model", values="auroc")
    comp = []
    for a, b in ev["comparisons"]:
        if a in auc and b in auc:
            m, lo, hi, p = corrected_t((auc[a] - auc[b]).to_numpy(), ev["outer_folds"])
            comp.append({"comparison": f"{a} - {b}", "auroc_difference": m, "ci_low": lo, "ci_high": hi, "p": p})
    comp = pd.DataFrame(comp)
    if len(comp):
        comp["p_holm"] = holm(comp["p"])

    tab = out / "tables"
    tab.mkdir(exist_ok=True)
    for t, fn, idx in ((per_fold, "per_fold", False), (summary, "summary", True),
                       (confusion, "confusion_matrices", True), (comp, "comparisons", False)):
        t.to_csv(tab / f"{fn}.csv", index=idx)
    note = "" if verified else "**TEST DATA, NOT THE FRAMINGHAM COHORT. DO NOT REPORT THESE NUMBERS.**\n\n"
    pm = lambda r, k: f"{r[k + '_mean']:.3f} ± {r[k + '_sd']:.3f}"
    cols = ["auroc", "auprc", "sensitivity", "specificity", "f1", "accuracy", "brier", "ece"]
    lines = [note + f"{len(seeds)} seeds x {ev['outer_folds']} folds, {n} patients. Values are mean ± SD over folds; "
             "the AUROC interval is a 95% patient bootstrap.\n",
             "| Model | AUROC 95% CI | " + " | ".join(c.upper() if len(c) < 6 else c for c in cols) + " |",
             "|" + "---|" * (len(cols) + 2)]
    for m, r in summary.iterrows():
        lines.append(f"| {m} | {r.auroc_ci_low:.3f} to {r.auroc_ci_high:.3f} | " + " | ".join(pm(r, c) for c in cols) + " |")
    if len(comp):
        lines += ["", "| AUROC comparison | Difference | 95% CI | p | p (Holm) |", "|---|---|---|---|---|"]
        lines += [f"| {r.comparison} | {r.auroc_difference:+.4f} | {r.ci_low:+.4f} to {r.ci_high:+.4f} | {r.p:.3f} | {r.p_holm:.3f} |"
                  for r in comp.itertuples()]
    (tab / "report.md").write_text("\n".join(lines) + "\n")
    return summary, comp
