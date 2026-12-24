"""Write every results table and all in-text numbers from manuscript/results/*.json, so text and tables cannot disagree.
usage: python make_tables.py   (paths are fixed relative to this file)"""
import json, os
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manuscript")
J = {k: json.load(open(f"{M}/results/{k}.json")) for k in ("framingham", "ptbxl", "cohort", "explain", "benchmark", "patient_graph", "settings")}
F, P, C, X, B, G, S = (J[k] for k in ("framingham", "ptbxl", "cohort", "explain", "benchmark", "patient_graph", "settings"))
CL = ["NORM", "MI", "STTC", "CD", "HYP"]
os.makedirs(f"{M}/tables", exist_ok=True)


def tab(name, caption, label, cols, head, rows, wide=False, note="", size=r"\small", blue=True):
    if not wide: size = r"\footnotesize\setlength{\tabcolsep}{4pt}"
    env = "table*" if wide else "table"
    body = "\n".join(r if r == r"\midrule" or r.endswith(r"\\") else r + r"\\" for r in rows)
    open(f"{M}/tables/{name}.tex", "w").write(
        f"\\begin{{{env}}}[t]\\centering{size}{chr(92) + 'color{blue}' if blue else ''}\n\\caption{{{caption}}}\\label{{{label}}}\n\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\\toprule\n{head}\\\\\\midrule\n{body}\n\\bottomrule\\end{{tabular}}"
        + (f"\n\\par\\smallskip\\begin{{minipage}}{{\\linewidth}}\\footnotesize {note}\\end{{minipage}}" if note else "") + f"\n\\end{{{env}}}\n")


pc = lambda v, d=1: f"{100 * v:.{d}f}"
ci = lambda c, d=1: f"[{100 * c[0]:.{d}f}, {100 * c[1]:.{d}f}]"
pm = lambda e, d=1: f"{100 * e['mean']:.{d}f}$\\,\\pm\\,${100 * e['sd']:.{d}f}"
pv = lambda p: "$<$0.001" if p < .001 else ("$>$0.99" if p > .99 else f"{p:.2f}" if p >= .095 else f"{p:.3f}")
mac = {}

# ---------------------------------------------------------------- cohort
rows = [f"{s} & {C[s]['records']:,} & {C[s]['patients']:,} & " + " & ".join(f"{v:,}" for v in C[s]["counts"]) for s in ("Train (1--8)", "Validation (9)", "Test (10)")]
rows += [r"\midrule \multicolumn{8}{@{}l}{\emph{Multi-label cohort (recordings can count in several classes)}}\\"]
rows += [f"{s} & {C['ml ' + s]['records']:,} & {C['ml ' + s]['patients']:,} & " + " & ".join(f"{v:,}" for v in C["ml " + s]["counts"]) for s in ("Train (1--8)", "Validation (9)", "Test (10)")]
tab("classdist", r"\rev{PTB-XL cohorts and class distribution for the official folds (number of recordings).}", "tab:classdist", "lrrrrrrr",
    "Partition & Recordings & Patients & " + " & ".join(CL), [r"\multicolumn{8}{@{}l}{\emph{Single-label cohort (primary five-class task)}}\\"] + rows, True)

# ---------------------------------------------------------------- settings
r = lambda a, b, c: f"{a} & {b} & {c}"
tab("hyper", "Training hyperparameters and settings for the Framingham and PTB-XL datasets.", "tab:training_config", r"p{0.24\linewidth}p{0.35\linewidth}p{0.35\linewidth}", "Parameter & Framingham & PTB-XL", [
    r("Input data", r"\rev{5 identical copies of 15 features}", "2~s windows, 12 leads"),
    r("Temporal encoder", "3-layer Bi-LSTM ($H=64$)", "3-layer Bi-LSTM ($H=32$, lead-shared)"),
    r("Graph construction", r"K-NN graph ($k=5$), \rev{training nodes only as sources}", r"Complete lead graph (mean/\rev{log-std})"),
    r("GAT architecture", r"2-layer: $4\times64\rightarrow1\times16$", r"2-layer: $4\times64\rightarrow1\times16$"),
    r("Feature fusion", "Learnable scalar fusion", "Learnable scalar fusion"),
    r("Loss function", "Focal + BCE", r"Focal + \rev{CE, class weights}"),
    r(r"\rev{Resampling}", r"\rev{\{none, SMOTE\}, chosen per fold: none in all folds}", r"\rev{None}"),
    r("Optimizer", r"AdamW, weight decay \rev{$\{10^{-4},10^{-2}\}$, chosen per fold}", r"AdamW, weight decay $10^{-4}$, \rev{one-cycle schedule}"),
    r("Learning rate", r"\rev{$\{10^{-3},3\times10^{-4},10^{-4}\}$, chosen per fold}", rf"\rev{{{S['lr_tex']} (peak)}}"),
    r("Dropout", r"\rev{0.3 or 0.5, chosen per fold}", "0.3"), r("Batch size", "32", "32"),
    r(r"\rev{Epochs}", r"\rev{$\leq$20, early stopping (patience 6)}", rf"\rev{{{S['epochs']}, best epoch on fold 9}}"),
    r("Validation strategy", r"5-fold CV, \rev{15\% of each training part for validation}", "Standard folds (1--8 train, 9 val, 10 test)"),
    r(r"\rev{Seeds}", r"\rev{3--5}", rf"\rev{{{S['seeds']}}}")], True, size=r"\footnotesize", blue=False)

# ---------------------------------------------------------------- framingham main
p, q, qe = F["proposed"], P["proposed"], P["proposed_ensemble"]; t = qe["triage"]["argmax"]
en = p["ensemble"]["macro_f1"]; cm = en["cm"]; tn, fp, fn, tp = (cm[k] for k in ("tn", "fp", "fn", "tp"))
f2 = lambda v: f"{v:.2f}"
P1, R1, P0, R0 = tp / (tp + fp), tp / (tp + fn), tn / (tn + fn), tn / (tn + fp); h = lambda a, b: 2 * a * b / (a + b)
tab("main", r"\rev{Per-class performance of the proposed model on unseen test data. Framingham: out-of-fold predictions of all 4,240 patients (each predicted once, five-seed ensemble). PTB-XL: binary view of the five-class output on fold 10 (three-seed ensemble).}", "tab:results", "llrllr",
    r"\multicolumn{3}{@{}l}{Framingham (CHD)} & \multicolumn{3}{l}{PTB-XL (NORM vs.\ Non-NORM)}\\\midrule Class & Metric & Value & Class & Metric & Value",
    [f"No CHD & Precision & {f2(P0)} & NORM & Precision & {f2(t['prec0'])}", f" & Recall & {f2(R0)} & & Recall & {f2(t['rec0'])}", f" & F1-score & {f2(h(P0, R0))} & & F1-score & {f2(t['f0'])}",
     f"CHD & Precision & {f2(P1)} & Non-NORM & Precision & {f2(t['prec1'])}", f" & Recall & {f2(R1)} & & Recall & {f2(t['rec1'])}", f" & F1-score & {f2(h(P1, R1))} & & F1-score & {f2(t['f1'])}",
     rf"\midrule Both & Accuracy & {f2((tp + tn) / 4240)} & Both & Accuracy & {f2(t['acc'])}"],
    note=rf"\rev{{Framingham counts: TN = {tn:,}, FP = {fp:,}, FN = {fn:,}, TP = {tp:,} (3,596 negative and 644 positive patients).}}")
mac.update(FramTN=f"{tn:,}", FramFP=f"{fp:,}", FramFN=str(fn), FramTP=str(tp), FramPoolPrec=pc(P1), FramPoolRec=pc(R1), FramPoolAcc=pc((tp + tn) / 4240), FramPoolSpec=pc(R0), FramPoolNPV=pc(P0))
nm = [("AUC-ROC", "auc"), ("Accuracy", "acc"), ("Balanced accuracy", "bacc"), ("Macro F1-score", "macro_f1"), ("F1-score (CHD)", "f1"), ("Recall (CHD)", "rec1"), ("Precision (CHD)", "prec1"), ("Average precision", "ap"), ("Brier score", "brier")]
tab("cv", r"5-fold stratified cross-validation results \rev{for the Framingham dataset (\%). Single model: averaged over five seeds. Ensemble: mean probability of the five seeds.}", "tab:kfold-cv-results", "lrrr", r"Metric & Single model & \multicolumn{2}{c}{\rev{Ensemble}}\\ & Mean$\,\pm\,$SD & Mean$\,\pm\,$SD & 95\% CI",
    [f"{n} & {pm(p[k])} & {pm(en[k])} & {ci(en[k]['ci'])}" for n, k in nm], note=rf"\rev{{SD over folds. For single models, the SD between seeds is {pc(p['auc']['seed_sd'])} points for AUC and {pc(p['acc']['seed_sd'])} for accuracy.}}")
tab("operating", r"\rev{Framingham results of the ensemble at three thresholds, each fixed on the validation parts (\%, mean over folds). The last row always predicts ``No CHD''.}", "tab:operating", "lrrrrr", r"\rev{Threshold} & Acc. & Bal.\ acc. & Macro F1 & Recall & Precision",
    [f"{n} & " + " & ".join(pc(p["ensemble"][k][m]["mean"]) for m in ("acc", "bacc", "macro_f1", "rec1", "prec1")) for n, k in (("Macro F1 (used)", "macro_f1"), ("Youden index", "youden"), ("Accuracy", "accuracy"))] + [r"\midrule No CHD for all & 84.8 & 50.0 & 45.9 & 0.0 & --"])

# ---------------------------------------------------------------- baselines on the same protocol
BN = [("Logistic regression", "lr"), ("Random forest", "rf"), ("Gradient boosting", "gb"), ("Multilayer perceptron", "mlp"), (r"\textbf{Proposed}", "proposed")]
rows = [r"\multicolumn{6}{@{}l}{\emph{Framingham, 5-fold cross-validation}}\\", r" & AUC & Accuracy & Bal.\ acc. & Macro F1 & $p$ (AUC)\\"]
rows += [f"{n} & {pm(F[k]['auc'])} & {pm(F[k]['acc'])} & {pm(F[k]['bacc'])} & {pm(F[k]['macro_f1'])} & " + ("--" if k == "proposed" else pv(F[k]["vs_auc"]["p"])) for n, k in BN]
rows += [r"\textbf{Proposed, five-seed ensemble} & " + " & ".join(pm(en[k]) for k in ("auc", "acc", "bacc", "macro_f1")) + " & --"]
rows += [r"\midrule \multicolumn{6}{@{}l}{\emph{PTB-XL, five classes, fold 10}}\\", r" & Macro AUC & Accuracy & Bal.\ acc. & Macro F1 & $p$ (Macro F1)\\"]
pp = lambda e, k: pc(e[k]) + (f"$\\,\\pm\\,${pc(e[k + '_sd'])}" if e.get(k + "_sd") is not None else "")
rows += [f"{n} & {pp(P[k], 'auc')} & {pp(P[k], 'acc')} & {pp(P[k], 'bacc')} & {pp(P[k], 'macro_f1')} & " + ("--" if k.startswith("proposed") else pv(P[k]["vs_macro_f1"]["p"]))
         for n, k in [("Logistic regression (lead descriptors)", "lr_descriptors"), ("Residual 1-D CNN", "cnn"), (r"\textbf{Proposed}", "proposed"), ("Residual 1-D CNN, three-seed ensemble", "cnn_ensemble"), (r"\textbf{Proposed, three-seed ensemble}", "proposed_ensemble")]]
tab("baselines", r"\rev{Comparison with baselines trained and tested under the identical protocol (values in \%). Framingham: mean$\,\pm\,$SD over folds. PTB-XL: mean$\,\pm\,$SD over seeds.}", "tab:baselines", "lrrrrr", r"Model", rows, True,
    note=r"\rev{$p$-values are unadjusted here and compare each model with the proposed one (ensembles with ensembles): corrected resampled $t$-test (Framingham) and patient-level bootstrap (PTB-XL).}")

# ---------------------------------------------------------------- ablation
AB = [("Configuration 1", "config1"), ("Configuration 2", "config2"), ("Configuration 3", "config3"), ("Configuration 4", "config4"), ("Fixed scalars ($\\gamma=\\delta=1$)", "fixed_scalars"),
      ("No temporal attention", "no_attention"), ("GAT only", "gat_only"), ("Bi-LSTM only", "bilstm_only"), (r"\textbf{Proposed model}", "proposed")]
rows = [r"\multicolumn{8}{@{}l}{\emph{Framingham}}\\"]
def dif(d): return f"{100 * d:+.1f}".replace("-", "$-$").replace("+", "$+$")
for n, k in AB:
    e = F[k]; rows.append(f"{n} & {e['params'] / 1e3:.0f}k & {e['seeds']} & {pm(e['auc'])} & {pm(e['acc'])} & {pm(e['macro_f1'])} & " + ("-- & --" if k == "proposed" else f"{dif(e['vs_auc']['diff'])} & {pv(e['vs_auc']['p_holm'])}"))
rows.append(r"\midrule \multicolumn{8}{@{}l}{\emph{PTB-XL}}\\")
AP = AB[:-1] + ([("Plain mean over leads", "mean_pool")] if S["lead_pool"] else []) + AB[-1:]
for n, k in AP:
    e = P[k]; rows.append(f"{n} & {e['params'] / 1e3:.0f}k & {e['seeds']} & {pp(e, 'auc')} & {pp(e, 'acc')} & {pp(e, 'macro_f1')} & " + ("-- & --" if k == "proposed" else f"{dif(e['vs_macro_f1']['diff'])} & {pv(e['vs_macro_f1']['p_holm'])}"))
tab("ablation", r"Ablation study on the Framingham and PTB-XL datasets \rev{(values in \%; mean$\,\pm\,$SD over folds for Framingham and over seeds for PTB-XL). $\Delta$ is proposed minus variant in AUC (Framingham) or macro F1 (PTB-XL), with Holm-adjusted $p$-values.}", "tab:ablation-merged", "lrrrrrrr",
    r"Configuration & Params & Seeds & (Macro) AUC & Accuracy & Macro F1 & $\Delta$ & $p$", rows, True)

# ---------------------------------------------------------------- sensitivity
SE = [("$W=1$ (no repetition)", "W1"), ("$W=3$", "W3"), ("$W=5$ (proposed)", "proposed"), ("$W=10$", "W10"), None, ("$k=3$", "k3"), ("$k=5$ (proposed)", "proposed"), ("$k=10$", "k10"), None,
      ("ReLU (proposed)", "proposed"), ("LeakyReLU", "act_leaky_relu"), ("PReLU", "act_prelu"), ("GELU", "act_gelu"), ("Swish", "act_swish")]
tab("sensitivity", r"\rev{Sensitivity of the Framingham results to the number of repetitions $W$, the number of neighbours $k$, and the activation function (\%, mean$\,\pm\,$SD over folds).}", "tab:sens", "lrrrr", "Setting & AUC & Accuracy & Macro F1 & $p$ (AUC)",
    [r"\midrule" if s is None else f"{s[0]} & {pm(F[s[1]]['auc'])} & {pm(F[s[1]]['acc'])} & {pm(F[s[1]]['macro_f1'])} & " + ("--" if s[1] == "proposed" else pv(F[s[1]]["vs_auc"]["p"])) for s in SE])

# ---------------------------------------------------------------- SMOTE
SM = [("AUC-ROC", "auc"), ("Accuracy", "acc"), ("Precision (No CHD)", "prec0"), ("Recall (No CHD)", "rec0"), ("Precision (CHD)", "prec1"), ("Recall (CHD)", "rec1"), ("F1-score (CHD)", "f1"), ("Macro F1", "macro_f1"), ("Brier score", "brier")]
rows = [f"{n} & " + " & ".join(pc(F[c][k]["mean"]) for c in ("proposed", "smote", "smotenc", "smote_before_split")) for n, k in SM]
rows.append(r"\midrule Recall (CHD), threshold 0.5 & " + " & ".join(pc(F[c]["rec1_at_half"]) for c in ("proposed", "smote", "smotenc", "smote_before_split")))
tab("smote", r"Impact of \rev{resampling} on the Framingham dataset \rev{(\%, 5-fold cross-validation). The last column applies SMOTE before splitting, which is \emph{wrong} and is shown only to quantify the leakage effect.}", "tab:smote_effect", "lrrrr",
    r"Metric & No resampling (used) & SMOTE & SMOTE-NC & \emph{Leaky order}", rows, True)

# ---------------------------------------------------------------- PTB-XL per class, triage
rows = [f"{c} & {f2(qe['prec'][i])} & {f2(qe['rec'][i])} & {f2(qe['f1'][i])} & {f2(qe['auc_c'][i])} & {int(qe['support'][i])}" for i, c in enumerate(CL)]
rows.append(rf"\midrule Macro average & {f2(sum(qe['prec']) / 5)} & {f2(qe['bacc'])} & {f2(qe['macro_f1'])} & {f2(qe['auc'])} & {int(sum(qe['support'])):,}")
rows.append(f"Accuracy & & & {f2(qe['acc'])} & & {int(sum(qe['support'])):,}")
tab("perclass", r"Per-class performance on PTB-XL \rev{(five classes, fold 10, per recording, ensemble of three seeds)}.", "tab:classification_metrics", "lrrrrr", r"Class & Precision & Recall & F1-score & \rev{AUC} & \rev{Support}", rows)
T = qe["triage"]
tab("triage", r"\rev{Binary triage view (Non-NORM is the positive class) at three operating points. Thresholds are fixed on fold 9 and applied to fold 10 (\%, ensemble of three seeds).}", "tab:triage", "lrrrr", "Operating point & Sensitivity & Specificity & Precision & Accuracy",
    [f"{n} & {pc(T[k]['rec1'])} & {pc(T[k]['rec0'])} & {pc(T[k]['prec1'])} & {pc(T[k]['acc'])}" for n, k in (("Five-class arg max", "argmax"), ("Youden threshold", "youden"), (r"95\% sensitivity on fold 9", "sens95"))])

# ---------------------------------------------------------------- neighbours
nb = sorted(G["neighbours"], key=lambda v: -v["alpha"])[:2]
tab("neighbours", r"\rev{Scaled feature values (robust scaling; 0 is the training median) for one test patient} and the two top-attended neighbours, illustrating the patient-similarity-based contribution of the GAT.", "tab:patient-neighbors", "lrrr",
    rf"Feature & Patient {G['patient']} & " + " & ".join(rf"Neighbour {i + 1} ($\alpha={n['alpha']:.2f}$)" for i, n in enumerate(nb)),
    [f"{f} & ${G['values'][i]:+.2f}$ & " + " & ".join(f"${n['values'][i]:+.2f}$" for n in nb) for i, f in enumerate(G["features"])])

# ---------------------------------------------------------------- efficiency
b, e = B["framingham"], B["ptbxl"]; ms = lambda d: f"{d['mean']:.2f}$\\,\\pm\\,${d['sd']:.2f}"
tab("efficiency", r"Computational efficiency of the proposed model \rev{(one CPU thread)}.", "tab:computational-efficiency", "lrr", "Metric & Framingham & PTB-XL",
    [f"Learnable parameters & {p['params']:,} & {q['params']:,}", f"Inference time, one patient or window (ms) & {ms(b['one'])} & {ms(e['one'])}", rf"\rev{{Inference time, 10~s recording (ms)}} & -- & {ms(e['record'])}",
     f"Throughput, batch of 128 (samples/s) & {128e3 / b['batch']['mean']:,.0f} & {128e3 / e['batch']['mean']:,.0f}"])

# ---------------------------------------------------------------- interpretability checks
D = X["deletion_k_1_3_6_12__top_bottom_random"]; A = X["attention_occlusion"]; av = lambda k: sum(a[k] for a in A) / len(A); mean = lambda v: sum(v) / len(v)
tab("explain", r"\rev{Quantitative checks of the explanations on fold 10. Values are the mean absolute change of the predicted probability (percentage points).}", "tab:explain", "lrrr", "Removed input & Top-ranked & Random & Bottom-ranked",
    [f"{k} of 24 lead descriptors (SHAP) & {pc(D[i][0], 2)} & {pc(D[i][2], 2)} & {pc(D[i][1], 2)}" for i, k in enumerate((1, 3, 6, 12))] + [rf"\midrule 10\% of time steps (attention) & {pc(av('top'), 2)} & {pc(av('random'), 2)} & {pc(av('bottom'), 2)}"])

# ---------------------------------------------------------------- numbers used in the text
for a, k in (("Proposed", "proposed"), ("Lr", "lr"), ("Rf", "rf"), ("Gb", "gb"), ("Mlp", "mlp"), ("Fixed", "fixed_scalars"), ("Wone", "W1"), ("GatOnly", "gat_only"), ("LstmOnly", "bilstm_only"), ("Smote", "smote"), ("Nc", "smotenc"), ("Leaky", "smote_before_split"), ("RfLeaky", "rf_leaky"), ("LrLeaky", "lr_leaky")):
    for m, l in (("auc", "Auc"), ("acc", "Acc"), ("macro_f1", "Mf"), ("f1", "Fone"), ("rec1", "Rec"), ("prec1", "Prec"), ("brier", "Brier"), ("bacc", "Bacc")):
        mac[f"Fr{a}{l}"] = pc(F[k][m]["mean"]); mac[f"Fr{a}{l}Sd"] = pc(F[k][m]["sd"]); mac[f"Fr{a}{l}Ci"] = ci(F[k][m]["ci"])
    if k != "proposed": mac[f"Fr{a}P"] = pv(F[k]["vs_auc"]["p"]); mac[f"Fr{a}D"] = dif(F[k]["vs_auc"]["diff"])
    if F[k].get("boot_auc_diff_ci"): c = F[k]["boot_auc_diff_ci"]; mac[f"Fr{a}Dci"] = f"[{dif(c[0])}, {dif(c[1])}]"
for m, l in (("auc", "Auc"), ("acc", "Acc"), ("macro_f1", "Mf"), ("f1", "Fone"), ("rec1", "Rec"), ("prec1", "Prec"), ("rec0", "Spec"), ("brier", "Brier"), ("bacc", "Bacc"), ("ap", "Ap")):
    mac[f"FrEns{l}"] = pc(en[m]["mean"]); mac[f"FrEns{l}Sd"] = pc(en[m]["sd"]); mac[f"FrEns{l}Ci"] = ci(en[m]["ci"])
    mac[f"FrYou{l}"] = pc(p["ensemble"]["youden"][m]["mean"]); mac[f"FrMaxacc{l}"] = pc(p["ensemble"]["accuracy"][m]["mean"]); mac[f"FrLrEns{l}"] = pc(F["lr"]["ensemble"]["macro_f1"][m]["mean"])
for a, k in (("Proposed", "proposed"), ("Ens", "proposed_ensemble"), ("CnnEns", "cnn_ensemble"), ("Fixed", "fixed_scalars"), ("Cnn", "cnn"), ("Lr", "lr_descriptors"), ("GatOnly", "gat_only"), ("LstmOnly", "bilstm_only"), ("NoAtt", "no_attention"), ("Cone", "config1"), ("Ctwo", "config2"), ("Cthree", "config3"), ("Cfour", "config4"), ("Mean", "mean_pool")):
    if k not in P: continue
    for m, l in (("auc", "Auc"), ("acc", "Acc"), ("macro_f1", "Mf"), ("bacc", "Bacc")):
        mac[f"Pt{a}{l}"] = pc(P[k][m]); mac[f"Pt{a}{l}Sd"] = pc(P[k][m + "_sd"]) if P[k].get(m + "_sd") is not None else "--"
        if m in P[k]["ci"]: mac[f"Pt{a}{l}Ci"] = ci(P[k]["ci"][m])
    if not k.startswith("proposed"):
        v = P[k]["vs_macro_f1"]; mac[f"Pt{a}D"] = dif(v["diff"]); mac[f"Pt{a}P"] = pv(v["p_holm"]); mac[f"Pt{a}Dci"] = f"[{dif(v['ci'][0])}, {dif(v['ci'][1])}]"
for m, k in (("Argmax", "argmax"), ("Youden", "youden"), ("Sens", "sens95")):
    for l, z in (("Se", "rec1"), ("Sp", "rec0"), ("Acc", "acc"), ("Prec", "prec1"), ("Npv", "prec0"), ("Fone", "f1"), ("FNorm", "f0"), ("Auc", "auc")): mac[f"Tri{m}{l}"] = pc(T[k][z])
for i, c in enumerate(CL):
    for l, z in (("Prec", "prec"), ("Rec", "rec"), ("F", "f1")): mac[f"Cl{c.title()}{l}"] = f2(qe[z][i])
u = P["multilabel_ensemble"]; mac.update(MlSingleAuc=pc(P["multilabel"]["auc"]), MlAucCi=ci(u["auc_ci_ensemble"]), MlCnnAuc=pc(P["cnn_multilabel_ensemble"]["auc"]), MlCnnMf=pc(P["cnn_multilabel_ensemble"]["macro_f1"]), MlAuc=pc(u["auc"]), MlMf=pc(u["macro_f1"]), MlExact=pc(u["exact"]), MlN=f"{u['n_test']:,}", MlAcc=pc(u["label_acc"]))
mac.update(PtbEpochs=str(S["epochs"]), PtbPilotText=S["pilot_text"], PoolingText=r"\rev{" + S["pooling_text"] + "}", GraphExample=S["graph_example"], PtbSeeds=str(S["seeds"]),
           FrGamma=f"{p['scalars'][0]:.2f}", FrDelta=f"{p['scalars'][1]:.2f}", PtGamma=f"{mean([s[0] for s in q['scalars']]):.2f}", PtDelta=f"{mean([s[1] for s in q['scalars']]):.2f}",
           FrMinBaseP=f"{min(F[k]['vs_auc']['p'] for k in ('lr', 'rf', 'gb', 'mlp')):.2f}",
           ShapStab=f"{mean(X['shap_rank_corr_between_seeds']):.2f}", AttStab=f"{mean(X['attention_corr_between_seeds']):.2f}", AttQrs=pc(mean(X["attention_mass_on_qrs_top10pct"])), AttPeak=f"{mean(X['attention_uniformity_max_over_mean']):.1f}",
           OccTop=pc(av("top"), 2), OccRand=pc(av("random"), 2), FramParams=f"{p['params']:,}", PtbParams=f"{q['params']:,}", FrMs=f"{b['one']['mean']:.1f}", PtMs=f"{e['record']['mean']:.1f}", FrEpochs=f"{p['epochs']:.0f}")
open(f"{M}/numbers.tex", "w").write("% generated by revision/make_tables.py, do not edit\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
print(len(mac), "macros,", len(os.listdir(f"{M}/tables")), "tables")
