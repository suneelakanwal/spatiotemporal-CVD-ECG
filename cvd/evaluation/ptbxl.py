"""Every reported PTB-XL number, computed from the saved test predictions.

The unit is the recording. The bootstrap draws PATIENTS, because some have several recordings, and uses the same patients for
every model. Seeds are evaluated separately and averaged; they are never combined into one model.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cvd.data.ptbxl import CLASSES
from cvd.evaluation.framingham import POINTS, adjusted_interval, holm, w_auprc, w_auroc, w_calibration
from cvd.training.ptbxl import TARGETS, folder_of


def load(cfg, out, models):
    preds, meta = {}, []
    for m in models:
        preds[m] = {}
        for s in cfg["evaluation"]["seeds"]:
            f = folder_of(out, m, s)
            if not (f / "run.json").exists():
                raise FileNotFoundError(f"unfinished run: {f}")
            meta.append(json.loads((f / "run.json").read_text()))
            preds[m][s] = pd.read_csv(f / "predictions.csv")
        first = next(iter(preds[m].values()))
        if any(not d.ecg_id.equals(first.ecg_id) for d in preds[m].values()) or first.ecg_id.duplicated().any():
            raise RuntimeError(f"{m}: every seed must score the same recordings once")
    if len({x["data_sha256"] for x in meta}) != 1:
        raise RuntimeError("runs were made from different data")
    return preds, meta


def threshold_metrics(y, flag, w):
    ratio = lambda a, b: np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
    tp, fp, fn, tn = (w @ v.astype(float) for v in (flag * y, flag * (1 - y), (1 - flag) * y, (1 - flag) * (1 - y)))
    return {"sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp), "ppv": ratio(tp, tp + fp), "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "accuracy": (tp + tn) / w.sum(1), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def one_run(d, W):
    """All metrics of one trained model for every row of W [draws, recordings]."""
    out = {}
    for k in TARGETS:
        y, s, p = (d[f"{c}_{k}"].to_numpy() for c in ("y", "score", "prob"))
        out[f"{k}.auroc"], out[f"{k}.auprc"] = w_auroc(y, s, W), w_auprc(y, s, W)
        out[f"{k}.brier"] = W @ (p - y) ** 2 / W.sum(1)
        out[f"{k}.calibration_intercept"], out[f"{k}.calibration_slope"] = w_calibration(y, p, W)
        for t in POINTS:
            out |= {f"{k}.{t}.{n}": v for n, v in threshold_metrics(y, d[f"flag_{t}_{k}"].to_numpy(), W).items()}
    for n in ("auroc", "auprc", "brier"):
        out[f"macro_{n}"] = np.mean([out[f"{k}.{n}"] for k in CLASSES], 0)       # five classes, without the screening view
    return out


def single_label_run(d, W):
    y, p = d.y.to_numpy(), d.predicted.to_numpy()
    C = np.stack([[W @ ((y == a) & (p == b)).astype(float) for b in range(5)] for a in range(5)])       # [true, predicted, draws]
    hit = np.stack([C[k, k] for k in range(5)])
    recall, f1 = hit / C.sum(1), 2 * hit / (C.sum(0) + C.sum(1))
    out = {"macro_f1": f1.mean(0), "balanced_accuracy": recall.mean(0), "accuracy": hit.sum(0) / W.sum(1)}
    out["macro_auroc"] = np.mean([w_auroc((y == c).astype(int), d[f"prob_{k}"].to_numpy(), W) for c, k in enumerate(CLASSES)], 0)
    out |= {f"{k}.f1": f1[c] for c, k in enumerate(CLASSES)} | {f"{k}.sensitivity": recall[c] for c, k in enumerate(CLASSES)}
    return out | {f"confusion.{CLASSES[a]}.{CLASSES[b]}": C[a, b] for a in range(5) for b in range(5)}


def patient_weights(d, draws, seed=0):
    who, n = np.unique(d.patient_id, return_inverse=True)[1], d.patient_id.nunique()
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)[:, who].astype(float)


def evaluate(runs, metrics, draws, chunk=250):
    """({metric: one value per seed}, {metric: bootstrap draws averaged over seeds})."""
    first = next(iter(runs.values()))
    W, one = patient_weights(first, draws), np.ones((1, len(first)))
    per_seed = [{k: v[0] for k, v in metrics(d, one).items()} for d in runs.values()]
    boot = {}
    for i in range(0, draws, chunk):
        parts = [metrics(d, W[i:i + chunk]) for d in runs.values()]
        for k in parts[0]:
            boot.setdefault(k, []).append(np.mean([p[k] for p in parts], 0))
    return {k: np.array([p[k] for p in per_seed]) for k in per_seed[0]}, {k: np.concatenate(v) for k, v in boot.items()}


def compare(seeds, boot, ev):
    """Paired macro-AUROC differences. Decision rule fixed in advance: adjusted p < 0.05 AND the 95% patient-bootstrap interval,
    widened by the variance between seeds, excludes 0. Exploratory comparisons never receive a decision."""
    rows = []
    for role, pairs in (("primary", [ev["primary_comparison"]]), ("secondary", ev["secondary_comparisons"]), ("exploratory", ev["exploratory_comparisons"])):
        for a, b in pairs:
            if a in seeds and b in seeds:
                d, draws = seeds[a]["macro_auroc"] - seeds[b]["macro_auroc"], boot[a]["macro_auroc"] - boot[b]["macro_auroc"]
                m = float(d.mean())
                lo, hi = adjusted_interval(m, draws, d)
                se = (hi - lo) / 2 / stats.norm.ppf(.975)
                rows.append({"role": role, "first": a, "second": b, "difference": m, "ci_low": lo, "ci_high": hi, "sd_between_seeds": d.std(ddof=1) if len(d) > 1 else np.nan,
                             "p": float(2 * stats.norm.sf(abs(m) / se)) if se else float(m == 0)})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_adjusted"] = t.p.where(t.role == "primary")
        i = t.role == "secondary"
        t.loc[i, "p_adjusted"] = holm(t.loc[i, "p"])
        clear = (t.p_adjusted < .05) & ((t.ci_low > 0) | (t.ci_high < 0))
        t["decision"] = np.where(t.role == "exploratory", "exploratory, none", np.where(clear, "difference supported", "no difference established"))
    return t


def subsets(preds):
    """The same predictions, evaluated on parts of the test fold or against alternative labels. Nothing is retrained."""
    rows = []
    for m, runs in preds.items():
        acc = {}
        for d in runs.values():
            Y, S = d[[f"y_{k}" for k in CLASSES]].to_numpy(), d[[f"score_{k}" for k in CLASSES]].to_numpy()
            known, n = d[[f"known_{k}" for k in CLASSES]].to_numpy(), Y.sum(1)
            macro = lambda T, u: np.mean([w_auroc(T[u, c], S[u, c], np.ones((1, u.sum())))[0] if 0 < T[u, c].sum() < u.sum() else np.nan for c in range(5)])
            for k, T, u in (("all recordings", Y, n >= 0), ("at least one target superclass", Y, n > 0), ("exactly one superclass (used by the five-class task)", Y, n == 1),
                            ("not used by the five-class task", Y, n != 1), ("labels without likelihood-0 codes", known, n >= 0)):
                acc.setdefault(k, []).append((u.sum(), macro(T, u)))
            u = n == 0
            for c, k in enumerate(CLASSES):
                acc.setdefault(f"no recorded target superclass: mean probability of {k}", []).append((u.sum(), d[f"prob_{k}"][u].mean()))
        rows += [{"model": m, "subset": k, "recordings": int(v[0][0]), "value": np.mean([x[1] for x in v]),
                  "measure": "mean probability" if k.startswith("no recorded") else "macro AUROC"} for k, v in acc.items()]
    return pd.DataFrame(rows)


def robustness(cfg, out, preds):
    rows = []
    for m in (m for m in preds if m in cfg["robustness"]["models"]):
        for s, d in preds[m].items():
            Y, one = d[[f"y_{k}" for k in CLASSES]].to_numpy(), np.ones((1, len(d)))
            macro = lambda P: np.mean([w_auroc(Y[:, c], P[:, c], one)[0] for c in range(5)])
            rows.append((m, "unchanged", macro(d[[f"score_{k}" for k in CLASSES]].to_numpy())))
            rows += [(m, k, macro(P)) for k, P in np.load(folder_of(out, m, s) / "robustness.npz").items()]
    return pd.DataFrame(rows, columns=["model", "test_inputs", "macro_auroc"]).groupby(["model", "test_inputs"], sort=False).mean().reset_index()


def report(cfg, out, models):
    out, ev = Path(out), cfg["evaluation"]
    preds, meta = load(cfg, out, models)
    seeds, boot, rows = {}, {}, []
    single = [m for m in models if cfg["models"][m].get("task") == "single_label"]
    for m in models:
        seeds[m], boot[m] = evaluate(preds[m], single_label_run if m in single else one_run, ev["bootstrap"])
        for k, v in seeds[m].items():
            lo, hi = adjusted_interval(float(np.mean(v)), boot[m][k], v)
            rows.append({"model": m, "metric": k, "estimate": np.mean(v), "ci_low": lo, "ci_high": hi, "sd_between_seeds": np.std(v, ddof=1) if len(v) > 1 else np.nan})
    multi = {m: preds[m] for m in models if m not in single}
    tables = {"metrics": pd.DataFrame(rows), "comparisons": compare({m: seeds[m] for m in multi}, {m: boot[m] for m in multi}, ev), "subsets": subsets(multi),
              "robustness": robustness(cfg, out, multi),
              "cost": pd.DataFrame(meta).groupby("model", sort=False)[["n_parameters", "epochs", "training_seconds", "predict_ms_per_recording"]].mean().reset_index()}
    (out / "tables").mkdir(exist_ok=True)
    for k, t in tables.items():
        t.to_csv(out / "tables" / f"{k}.csv", index=False)
    warn = "" if all(x["data_verified"] for x in meta) else "**TEST DATA, NOT PTB-XL. DO NOT REPORT THESE NUMBERS.**\n\n"
    M = tables["metrics"].set_index(["model", "metric"])
    cell = lambda m, k: "{estimate:.3f} ({ci_low:.3f} to {ci_high:.3f})".format(**M.loc[(m, k)])
    L = [warn + "Brackets: approximate intervals (nominal 95%), patient bootstrap widened by the variance between seeds.\n", "| Model | Macro AUROC | Macro AUPRC | Macro Brier |", "|---|---|---|---|"]
    L += [f"| {m} | {cell(m, 'macro_auroc')} | {cell(m, 'macro_auprc')} | {cell(m, 'macro_brier')} |" for m in multi]
    L += ["", "| Role | Comparison | Difference | Interval | Adjusted p | Decision |", "|---|---|---|---|---|---|"]
    L += [f"| {r.role} | {r.first} - {r.second} | {r.difference:+.4f} | {r.ci_low:+.4f} to {r.ci_high:+.4f} | {'' if pd.isna(r.p_adjusted) else format(r.p_adjusted, '.3f')} | {r.decision} |"
          for r in tables["comparisons"].itertuples(name="R", index=False)]
    if single:
        L += ["", "| Five exclusive classes | Macro F1 | Balanced accuracy |", "|---|---|---|"] + [f"| {m} | {cell(m, 'macro_f1')} | {cell(m, 'balanced_accuracy')} |" for m in single]
    (out / "tables/report.md").write_text("\n".join(L) + "\n")
    return tables
