"""Every reported number is computed here from the saved prediction files.

Metrics are functions of patient weights. Weights of 1 give the estimate; bootstrap weights give its
interval. A resampled patient carries the predictions from all repeats, so repeated predictions of
one patient are never treated as independent.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cvd.data import outcome
from cvd.figures import BLUE, INK, MUTED, ORANGE, plt, save
from cvd.evaluation import outcome_sensitivity
from cvd.training.framingham import run_dir

POINTS = {"youden": "Youden (exploratory)", "specificity_target": "80% specificity", "sensitivity_target": "80% sensitivity"}


# ---------------------------------------------------------------- weighted metrics; W is [draws, patients]

def w_auroc(y, s, W):
    a, b = s[y == 1][:, None], s[y == 0][None]
    win = ((a > b) + 0.5 * (a == b)).astype(W.dtype)
    wp, wn = W[:, y == 1], W[:, y == 0]
    return ((wp @ win) * wn).sum(1) / (wp.sum(1) * wn.sum(1))


def w_auprc(y, s, W):
    """Average precision, with tied scores handled as one threshold."""
    o = np.argsort(-s, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(s[o])), len(s) - 1]
    tp, flagged = np.cumsum(W[:, o] * y[o], 1)[:, end], np.cumsum(W[:, o], 1)[:, end]
    prec = np.divide(tp, flagged, out=np.zeros_like(tp), where=flagged > 0)
    return (np.diff(tp, axis=1, prepend=0) * prec).sum(1) / tp[:, -1]


def w_calibration(y, p, W, steps=12):
    """Calibration intercept and slope on the log-odds scale. Ideal: 0 and 1.

    slope: b in logit P(y=1) = a + b * logit(p).
    intercept: a in logit P(y=1) = a + logit(p), that is, with the slope held at 1 (calibration in the large).
    Both are maximum-likelihood fits by Newton's method, one per row of W.
    """
    p = np.clip(p, 1e-7, 1 - 1e-7)
    x = np.log(p / (1 - p))
    a, b, only = np.zeros(len(W)), np.ones(len(W)), np.zeros(len(W))
    for _ in range(steps):
        q = 1 / (1 + np.exp(-(a[:, None] + b[:, None] * x)))
        v, e = W * q * (1 - q), W * (y - q)
        g0, g1, h00, h01, h11 = e.sum(1), e @ x, v.sum(1), v @ x, v @ (x * x)
        det = h00 * h11 - h01**2
        a, b = a + (h11 * g0 - h01 * g1) / det, b + (h00 * g1 - h01 * g0) / det
        q = 1 / (1 + np.exp(-(only[:, None] + x)))
        only = only + (W * (y - q)).sum(1) / (W * q * (1 - q)).sum(1)
    return only, b


def calibration_points(y, p, bins=10):
    """Mean predicted risk and observed rate in equal-sized groups ordered by predicted risk."""
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    return np.array([[p[g].mean(), y[g].mean()] for g in groups])


def estimates(runs, W):
    """runs: {(seed, fold): predictions}. AUROC and AUPRC per fold, other metrics per repeat, then averaged."""
    out, div = {}, lambda a, b: np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
    add = lambda k, v, n: out.__setitem__(k, out.get(k, 0) + v / n)
    for d in runs.values():
        y, s, w = d.y_true.to_numpy(), d.score.to_numpy(), W[:, d.row_id.to_numpy()]
        add("auroc", w_auroc(y, s, w), len(runs))
        add("auprc", w_auprc(y, s, w), len(runs))
    seeds = sorted({k[0] for k in runs})
    for seed in seeds:
        d = pd.concat([v for k, v in runs.items() if k[0] == seed])
        y, p, w, n = d.y_true.to_numpy(), d.prob.to_numpy(), W[:, d.row_id.to_numpy()], len(seeds)
        add("brier", w @ (p - y) ** 2 / w.sum(1), n)
        a, b = w_calibration(y, p, w)
        add("calibration_intercept", a, n)
        add("calibration_slope", b, n)
        for t in POINTS:
            f = d[f"flag_{t}"].to_numpy()
            tp, fp, fn, tn = (w @ v.astype(W.dtype) for v in (f * y, f * (1 - y), (1 - f) * y, (1 - f) * (1 - y)))
            for k, v in {"sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp), "ppv": div(tp, tp + fp),
                         "npv": div(tn, tn + fn), "f1": 2 * tp / (2 * tp + fp + fn), "accuracy": (tp + tn) / w.sum(1),
                         "tp": tp, "fp": fp, "fn": fn, "tn": tn}.items():
                add(f"{t}.{k}", v, n)
    return out


def bootstrap(preds, n, draws, seed=0, chunk=250):
    """The same resampled patients are used for every model, which keeps comparisons paired."""
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    out = {}
    for name, runs in preds.items():
        parts = [estimates(runs, counts[i:i + chunk].astype(float)) for i in range(0, draws, chunk)]
        out[name] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out


def by_repeat(runs, n):
    """Point estimates from each repeat separately: {metric: [repeats]}."""
    one = np.ones((1, n))
    parts = [estimates({k: v for k, v in runs.items() if k[0] == s}, one) for s in sorted({k[0] for k in runs})]
    return {k: np.array([p[k][0] for p in parts]) for k in parts[0]}


def adjusted_interval(estimate, draws, repeats, level=0.95):
    """Patient-bootstrap interval with the variance between repeats added.

    A heuristic, checked by simulation only. Target: the average true value of the models and thresholds
    actually fitted (coverage 92-100% for every metric). For models refitted in new cohorts it is too narrow
    for several threshold metrics (docs/threshold_interval_coverage.csv).

    The plain bootstrap keeps predictions fixed, so it ignores each patient's effect on the models that
    scored other patients, and is too narrow (docs/FRAMINGHAM_DESIGN.md, section 5.4). Centring on the
    estimate also removes the upward shift that duplicated patients cause in average precision.
    """
    extra = np.var(repeats, ddof=1) if len(repeats) > 1 else 0.0
    h = stats.norm.ppf(0.5 + level / 2) * np.sqrt(np.nanvar(draws, ddof=1) + extra)
    return estimate - h, estimate + h


# ---------------------------------------------------------------- comparisons

def corrected_interval(diff, folds, level=0.95):
    """Nadeau-Bengio interval for repeated k-fold cross-validation; see docs/FRAMINGHAM_DESIGN.md section 5."""
    n, m = len(diff), float(np.mean(diff))
    se = float(np.sqrt((1 / n + 1 / (folds - 1)) * np.var(diff, ddof=1)))
    if se == 0:
        return m, m, m, 1.0 if m == 0 else 0.0
    q = stats.t.ppf(0.5 + level / 2, n - 1) * se
    return m, m - q, m + q, float(2 * stats.t.sf(abs(m / se), n - 1))


def holm(p):
    p = np.asarray(p, float)
    out, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def interpret(lo, hi, benchmark):
    """Describes the interval of the paired difference. Superiority is decided by the rule in section 5.5 of the design."""
    text = "excludes 0, favours first" if lo > 0 else "excludes 0, favours second" if hi < 0 else "includes 0"
    if -benchmark < lo and hi < benchmark:
        return text + f"; within ±{benchmark}"
    if lo > benchmark or hi < -benchmark:
        return text + f"; beyond ±{benchmark}"
    return text + f"; differences of {benchmark} or more not excluded"


def compare(auc, boot, reps, ev):
    """auc: AUROC table [(seed, fold) x model]."""
    rows, sec = [], ev["secondary_comparisons"]
    plan = [("primary", 0.95, [ev["primary_comparison"]]), ("secondary", 1 - 0.05 / len(sec), sec),
            ("exploratory", 0.95, ev["exploratory_comparisons"])]
    for role, level, pairs in plan:
        for a, b in pairs:
            if a not in auc or b not in auc:
                continue
            m, lo, hi, p = corrected_interval((auc[a] - auc[b]).to_numpy(), ev["outer_folds"], level)
            q = adjusted_interval(m, boot[a]["auroc"] - boot[b]["auroc"], reps[a]["auroc"] - reps[b]["auroc"], level)
            rows.append({"role": role, "first": a, "second": b, "difference": m, "level": level, "ci_low": lo, "ci_high": hi,
                         "bootstrap_low": q[0], "bootstrap_high": q[1], "p": p,
                         "interpretation": interpret(lo, hi, ev["benchmark"])})
    t = pd.DataFrame(rows)
    if len(t):
        t["p_adjusted"] = t["p"].where(t.role == "primary")
        i = t.role == "secondary"
        t.loc[i, "p_adjusted"] = holm(t.loc[i, "p"])
        # Decision rule fixed in advance: adjusted p below 0.05 AND the adjusted bootstrap interval excludes 0
        # on the same side. Exploratory comparisons never receive a decision.
        same_side = np.where(t.difference > 0, t.bootstrap_low > 0, t.bootstrap_high < 0)
        t["decision"] = np.where(t.role == "exploratory", "exploratory, none",
                                 np.where((t.p_adjusted < 0.05) & same_side, "difference supported", "not established"))
    return t


# ---------------------------------------------------------------- reports

def load_predictions(cfg, out, models, seeds):
    preds, meta, hashes = {}, [], set()
    for name in models:
        preds[name] = {}
        for s in seeds:
            for f in range(cfg["evaluation"]["outer_folds"]):
                d = run_dir(out, name, s, f)
                if not (d / "run.json").exists():
                    raise FileNotFoundError(f"unfinished run: {d}")
                m = json.loads((d / "run.json").read_text())
                hashes.add(m["data_sha256"])
                meta.append(m)
                preds[name][s, f] = pd.read_csv(d / "predictions.csv")
            ids = np.sort(np.concatenate([preds[name][s, f].row_id for f in range(cfg["evaluation"]["outer_folds"])]))
            if not np.array_equal(ids, np.arange(len(ids))):
                raise RuntimeError(f"{name} seed {s}: each patient must be tested exactly once")
    if len(hashes) != 1:
        raise RuntimeError("runs were made from different data files")
    return preds, meta, len(ids)


def report(cfg, out, models, seeds, censoring_weights=None):
    out, ev = Path(out), cfg["evaluation"]
    preds, meta, n = load_predictions(cfg, out, models, seeds)
    boot = bootstrap(preds, n, ev["bootstrap"])
    reps = {m: by_repeat(preds[m], n) for m in models}
    one = np.ones((1, n))
    rows = []
    for m in models:
        for k, v in estimates(preds[m], one).items():
            lo, hi = adjusted_interval(float(v[0]), boot[m][k], reps[m][k])
            rows.append({"model": m, "metric": k, "estimate": float(v[0]), "ci_low": lo, "ci_high": hi})
    metrics = pd.DataFrame(rows)
    per_fold = pd.DataFrame([{"model": m, "seed": s, "fold": f, "auroc": w_auroc(d.y_true.to_numpy(), d.score.to_numpy(), np.ones((1, len(d))))[0],
                              "auprc": w_auprc(d.y_true.to_numpy(), d.score.to_numpy(), np.ones((1, len(d))))[0]}
                             for m in models for (s, f), d in preds[m].items()])
    repeat_sd = {m: np.std(reps[m]["auroc"], ddof=1) if len(seeds) > 1 else np.nan for m in models}
    comp = compare(per_fold.pivot(index=["seed", "fold"], columns="model", values="auroc"), boot, reps, ev)
    cost = pd.DataFrame(meta).groupby("model", sort=False).agg(
        parameters=("n_parameters", "median"), tuning_seconds=("selection_seconds", "mean"),
        refit_seconds=("fit_seconds", "mean"), predict_ms_per_patient=("predict_ms_per_patient", "mean"))
    tab = out / "tables"
    tab.mkdir(exist_ok=True)
    for t, name in ((metrics, "metrics"), (per_fold, "per_fold"), (comp, "comparisons"), (cost.reset_index(), "cost")):
        t.to_csv(tab / f"{name}.csv", index=False)
    robust = robustness(cfg, out, models, seeds, preds)
    robust.to_csv(tab / "robustness.csv", index=False)
    if (run_dir(out, models[0], seeds[0], 0) / "unknown_outcome.csv").exists():
        pairs = [p for p in [ev["primary_comparison"], *ev["secondary_comparisons"]] if set(p) <= set(models)]
        outcome_sensitivity.table(out, preds, pairs, ev["outer_folds"], censoring_weights).to_csv(tab / "outcome_sensitivity.csv", index=False)

    M = metrics.set_index(["model", "metric"])
    cell = lambda m, k: "{estimate:.3f} ({ci_low:.3f} to {ci_high:.3f})".format(**M.loc[(m, k)])
    warn = "" if all(x["data_verified"] for x in meta) else "**TEST DATA, NOT THE FRAMINGHAM COHORT. DO NOT REPORT THESE NUMBERS.**\n\n"
    rate = float(np.concatenate([d.y_true for (s, _), d in preds[models[0]].items() if s == seeds[0]]).mean())
    L = [warn + f"{n} patients, {len(seeds)} repeats of {ev['outer_folds']} outer folds. Brackets are 95% "
         "patient-bootstrap intervals adjusted for variation between repeats (a heuristic). They describe the models "
         "and thresholds fitted in this cohort. For threshold metrics they are too narrow for new cohorts.\n",
         f"Event rate {100 * rate:.1f}%. References for a model with no skill: AUROC 0.500, AUPRC {rate:.3f}, Brier score "
         f"{rate * (1 - rate):.3f}. Flagging nobody would be {100 * (1 - rate):.1f}% accurate, so accuracy is not reported here.\n",
         "## Discrimination and calibration\n",
         "| Model | AUROC | SD between repeats | AUPRC | Brier | Calibration slope | Calibration intercept |", "|" + "---|" * 7]
    L += [f"| {m} | {cell(m, 'auroc')} | {repeat_sd[m]:.4f} | {cell(m, 'auprc')} | {cell(m, 'brier')} | "
          f"{cell(m, 'calibration_slope')} | {cell(m, 'calibration_intercept')} |" for m in models]
    for t, label in POINTS.items():
        L += ["", f"## Threshold set in inner cross-validation: {label}\n",
              "| Model | Sensitivity | Specificity | PPV | NPV | F1 | TP | FP | FN | TN |", "|" + "---|" * 10]
        L += [f"| {m} | " + " | ".join(cell(m, f"{t}.{k}") for k in ("sensitivity", "specificity", "ppv", "npv", "f1")) + " | "
              + " | ".join(f"{M.loc[(m, f'{t}.{k}')].estimate:.0f}" for k in ("tp", "fp", "fn", "tn")) + " |" for m in models]
    if len(comp):
        L += ["", "## AUROC comparisons\n", "| Role | Comparison | Difference | Corrected interval | Adjusted bootstrap interval | Level | Adjusted p | What the corrected interval shows | Decision |", "|" + "---|" * 9]
        L += [f"| {r.role} | {r.first} − {r.second} | {r.difference:+.4f} | {r.ci_low:+.4f} to {r.ci_high:+.4f} | "
              f"{r.bootstrap_low:+.4f} to {r.bootstrap_high:+.4f} | {100 * r.level:.1f}% | "
              f"{'' if pd.isna(r.p_adjusted) else format(r.p_adjusted, '.3f')} | {r.interpretation} | {r.decision} |" for r in comp.itertuples(name="R", index=False)]
    (tab / "report.md").write_text("\n".join(L) + "\n")
    figures(out / "figures", preds, metrics, comp, ev)
    return metrics, comp


# Same models and scores; only the patients counted as "no CHD" change.
STATUS_CHECKS = {"without_patients_of_unknown_10y_status": [outcome.ENDED],
                 "without_early_deaths_and_unknown_status": [outcome.DIED, outcome.ENDED]}


def robustness(cfg, out, models, seeds, preds):
    rows = []
    for m in (m for m in models if m in cfg["robustness"]["models"]):
        acc = {}
        for (s, f), d in preds[m].items():
            r = pd.read_csv(run_dir(out, m, s, f) / "robustness.csv")
            y, one = d.y_true.to_numpy(), np.ones((1, len(d)))
            c = d.complete_record.to_numpy() == 1
            acc.setdefault("unchanged", []).append(w_auroc(y, d.score.to_numpy(), one)[0])
            acc.setdefault("complete_records_only", []).append(w_auroc(y[c], d.score.to_numpy()[c], one[:, c])[0])
            if "status" in d:
                for k, drop in STATUS_CHECKS.items():
                    use = ~d.status.isin(drop).to_numpy()
                    acc.setdefault(k, []).append(w_auroc(y[use], d.score.to_numpy()[use], one[:, use])[0])
            for k in r.columns[2:]:
                acc.setdefault(k, []).append(w_auroc(y, r[k].to_numpy(), one)[0])
        rows += [{"model": m, "test_inputs": k, "auroc": np.mean(v), "change": np.mean(v) - np.mean(acc["unchanged"])} for k, v in acc.items()]
    return pd.DataFrame(rows, columns=["model", "test_inputs", "auroc", "change"])


def figures(folder, preds, metrics, comp, ev):
    main = ev["primary_comparison"][0]
    shown = [(m, c) for m, c in ((main, BLUE), ("logreg", ORANGE)) if m in preds]
    names = {main: main.replace("_", " ").capitalize(), "logreg": "Logistic regression"}
    a = metrics[metrics.metric == "auroc"].iloc[::-1]
    fig, ax = plt.subplots()
    ax.hlines(range(len(a)), a.ci_low, a.ci_high, color=BLUE, lw=2.5)
    ax.plot(a.estimate, range(len(a)), "o", color=BLUE, ms=8)
    ax.set_yticks(range(len(a)), a.model, fontsize=min(16, 300 / len(a)))
    ax.set(xlabel="AUROC, 95% interval")
    save(fig, folder, "auroc_by_model")
    c = comp[comp.role != "exploratory"].iloc[::-1] if len(comp) else comp
    if len(c):
        fig, ax = plt.subplots()
        ax.axvspan(-ev["benchmark"], ev["benchmark"], color="#eeede8", lw=0)
        ax.axvline(0, color=MUTED, lw=1.5, ls="--")
        ax.hlines(range(len(c)), c.ci_low, c.ci_high, color=BLUE, lw=2.5)
        ax.plot(c.difference, range(len(c)), "o", color=BLUE, ms=10)
        ax.set_yticks(range(len(c)), [f"vs {r.second}\n({r.role})" for r in c.itertuples()], fontsize=14)
        ax.set(xlabel=f"AUROC difference, {main.replace('_', ' ')} minus other", ylim=(-0.6, len(c) - 0.4))
        save(fig, folder, "comparisons")
    if not shown:
        return
    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls="--")
    for m, col in shown:
        curves = []
        for d in preds[m].values():
            o = np.argsort(-d.score.to_numpy(), kind="stable")
            y = d.y_true.to_numpy()[o]
            curves.append(np.interp(grid, np.r_[0, np.cumsum(1 - y) / (1 - y).sum()], np.r_[0, np.cumsum(y) / y.sum()]))
        ax.plot(grid, np.mean(curves, 0), color=col, lw=2.5, label=names[m])
    ax.set(xlabel="1 − specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(frameon=False, loc="lower right")
    save(fig, folder, "roc")
    fig, ax = plt.subplots()
    top = 0
    for m, col in shown:
        per = []
        for s in sorted({k[0] for k in preds[m]}):
            d = pd.concat([v for k, v in preds[m].items() if k[0] == s])
            per.append(calibration_points(d.y_true.to_numpy(), d.prob.to_numpy()))
        x, y = np.mean(per, 0).T
        top = max(top, x.max(), y.max())
        ax.plot(x, y, "o-", color=col, lw=2.5, ms=8, label=names[m])
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1.5, ls="--")
    ax.set(xlabel="Predicted risk (tenths of patients)", ylabel="Observed CHD rate", xlim=(0, top * 1.08), ylim=(0, top * 1.08))
    ax.legend(frameon=False, loc="upper left")
    save(fig, folder, "calibration")
    m = shown[0][0]
    v = metrics[metrics.model == m].set_index("metric").estimate
    C = np.array([[v["sensitivity_target.tn"], v["sensitivity_target.fp"]], [v["sensitivity_target.fn"], v["sensitivity_target.tp"]]])
    share = C / C.sum(1, keepdims=True)
    fig, ax = plt.subplots()
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{C[i, j]:,.0f}\n({100 * share[i, j]:.0f}%)", ha="center", va="center", fontsize=22,
                    color="white" if share[i, j] > 0.6 else INK)
    ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
    ax.set_yticks([0, 1], ["No CHD", "CHD"])
    ax.set(xlabel="Prediction (80% sensitivity threshold)", ylabel="Outcome")
    save(fig, folder, "confusion_matrix")


def pilot_report(cfg, out, models, seeds, folds):
    """Reads selection files only. Test predictions do not exist at this stage."""
    out, rows = Path(out), []
    fig, ax = plt.subplots()
    for m in models:
        for s in seeds:
            for f in folds:
                d = run_dir(out, m, s, f)
                j = json.loads((d / "selection.json").read_text())
                p = pd.read_csv(d / "inner_predictions.csv")
                one, y = np.ones((1, len(p))), p.y_true.to_numpy()
                best = max(j["candidates"], key=lambda c: c["inner_auroc"])
                rows.append({"model": m, "seed": s, "fold": f, "inner_auroc": best["inner_auroc"],
                             "lowest_inner_fold": min(best["inner_auroc_by_fold"]), "highest_inner_fold": max(best["inner_auroc_by_fold"]),
                             "inner_auprc": w_auprc(y, p.score.to_numpy(), one)[0], "score_sd": p.score.std(),
                             "flagged_share": (p.prob >= j["thresholds"]["youden"]).mean(), "epochs": j["epochs"],
                             "chosen": json.dumps(j["chosen"]), "fits": j["n_fits"], "seconds": j["seconds"]})
                if m == cfg["evaluation"]["primary_comparison"][0] and f == folds[0] and s == seeds[0]:
                    h = pd.read_csv(d / "inner_history.csv")
                    h = h[h.candidate == j["candidates"].index(best)]
                    for i, g in h.groupby("inner_fold"):
                        ax.plot(g.epoch, g.train_loss, color=BLUE, lw=2, label="Training" if i == 0 else None)
                        ax.plot(g.epoch, g.val_loss, color=ORANGE, lw=2, label="Validation" if i == 0 else None)
    t = pd.DataFrame(rows)
    tab = out / "tables"
    tab.mkdir(exist_ok=True)
    t.to_csv(tab / "pilot.csv", index=False)
    if ax.lines:
        ax.set(xlabel="Epoch", ylabel="Weighted loss")
        ax.legend(frameon=False)
        save(fig, out / "figures", "pilot_learning_curves")
    plt.close(fig)
    return t
