# Gate 2: statistical and implementation verification

| Item | Result |
|---|---|
| Code commit tested | `2beffbf721078074f8fd0eb71da7f18d66dae6aa` |
| Tests | 119 of 119 passed (108 before this review, 11 added) |
| Planted bugs | 10 of 10 detected |
| Version 2 models trained on the cohort | **none** |
| Superseded version 1 runs | archived, unchanged, excluded |

All results here come from **artificial data**. This report was committed after the code it describes.

## 1. Adjusted bootstrap

**Your reading of the code is correct.** `bootstrap()` performs ordinary patient-level multinomial resampling and nothing else. The between-repeat term is added afterwards, in a separate function, `adjusted_interval()`. The earlier report did not say this clearly.

### Definition

For a metric with estimate θ̂:

- θ̂_r is the estimate from repeat r alone (r = 1…R, R = 5), and θ̂ is the mean of the θ̂_r.
- θ*_b is the whole estimate recalculated with bootstrap patient weights b (b = 1…B, B = 2,000).
- V_boot = variance of the θ*_b. V_rep = variance of the θ̂_r, with divisor R − 1.

**Interval: θ̂ ± z × √(V_boot + V_rep)**

The *estimate* is not adjusted, only the width of the interval. For a comparison, θ is the paired difference between two models.

### Code (`cvd/evaluation/framingham.py`)

```python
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
```

Called from `report()` for each metric and from `compare()` for paired differences.

### How repeated predictions are handled

- One weight is drawn per **patient**. It applies to all five of that patient's predictions, and to both models in a comparison.
- Five copies of the same repeat give exactly the same bootstrap interval as one (`test_repeating_predictions_does_not_shrink_the_bootstrap`).

### Is it appropriate? It is a heuristic

**The adjustment is a heuristic. It is not a theoretically validated correction.**

- The plain bootstrap holds predictions fixed. It ignores that each patient also trained the models that scored other patients, so it is too narrow.
- V_rep measures how much results move when the same patients are split differently. This reflects instability of training, but it is **not** the missing variance itself.
- If V_rep were only noise from splitting, theory would suggest adding V_rep / R. The full V_rep is added as a deliberately wider stand-in.
- With 5 repeats, V_rep is itself imprecise.
- The justification is empirical, limited to the simulated settings below, and holds for one target only: the **fitted models**. Graph networks were not simulated.

### Coverage

**Two targets must be kept apart.**

- **Fitted models:** the average true value of the 25 models and thresholds produced from this cohort.
- **New cohorts:** the average value if the whole procedure were repeated on new cohorts of the same size.

**One model, all metrics.** 200 artificial cohorts of 4,240 patients. Calibration and thresholds are chosen by the production functions from inner predictions. Values are logistic regression / boosting. Simulation error is about ±1.5 points near 95% and ±3.5 near 60%.

| Metric | Adjusted bootstrap: fitted models | Adjusted bootstrap: new cohorts | Nadeau-Bengio: new cohorts |
|---|---|---|---|
| auroc | 95% / 96% | 95% / 93% | 98% / 95% |
| auprc | 94% / 92% | 93% / 90% | 93% / 91% |
| brier | 94% / 92% | 94% / 93% | 53% / 48% |
| calibration intercept | 96% / 96% | 100% / 100% | 100% / 100% |
| calibration slope | 97% / 97% | 100% / 100% | 100% / 100% |
| Youden: sensitivity | 99% / 100% | 82% / 92% | 93% / 98% |
| Youden: specificity | 100% / 100% | 74% / 85% | 86% / 98% |
| Youden: ppv | 98% / 98% | 92% / 92% | 85% / 90% |
| Youden: npv | 96% / 97% | 92% / 94% | 90% / 92% |
| Youden: f1 | 98% / 97% | 94% / 96% | 92% / 90% |
| 80% specificity: sensitivity | 97% / 98% | 96% / 96% | 97% / 96% |
| 80% specificity: specificity | 97% / 96% | 100% / 100% | 100% / 100% |
| 80% specificity: ppv | 97% / 97% | 98% / 98% | 94% / 94% |
| 80% specificity: npv | 96% / 98% | 94% / 96% | 85% / 85% |
| 80% specificity: f1 | 98% / 98% | 96% / 97% | 96% / 96% |
| 80% sensitivity: sensitivity | 97% / 97% | 100% / 100% | 100% / 100% |
| 80% sensitivity: specificity | 98% / 100% | 57% / 66% | 74% / 79% |
| 80% sensitivity: ppv | 96% / 96% | 88% / 88% | 56% / 57% |
| 80% sensitivity: npv | 94% / 94% | 98% / 98% | 98% / 96% |
| 80% sensitivity: f1 | 95% / 94% | 90% / 90% | 68% / 65% |

**Paired AUROC differences.** 400 artificial cohorts per column, using the production functions. Simulation error is about ±1 point.

| Interval | Level | Models that differ | Truly equal models |
|---|---|---|---|
| Nadeau-Bengio | 95.0% | 98.2% | 93.8% |
| Nadeau-Bengio | 98.3% | 99.2% | 98.2% |
| adjusted bootstrap | 95.0% | 97.5% | 93.5% |
| adjusted bootstrap | 98.3% | 99.2% | 98.8% |

With truly equal models, the full decision rule (section 3) declared a difference in 5.0% of cohorts. With a true difference of 0.018 it did so in 73.5%.

**Findings**

- **The earlier claim was too broad.** 93–95% applied to AUROC only. Across all later checks, single-model AUROC coverage for new cohorts was 92–95%.
- **Fitted models:** 92–100% for every metric. This is now the stated target.
- **New cohorts:** too narrow for several threshold metrics. The worst is specificity at 80% sensitivity (57% / 66%). A different cohort gives a different threshold, and all five repeats share one cohort, so the interval cannot see that variation.
- **Nadeau-Bengio is not a general replacement.** It fails badly for the Brier score and for PPV at 80% sensitivity.
- **AUPRC** averages about 0.01 too high at this fold size, which lowers its coverage.
- **Calibration intercept and slope:** the 100% for new cohorts means the intervals are far wider than needed for that target.
- An additional check with one fixed 15% cut-off gave 40–88% for sensitivity and specificity. The pipeline never uses a fixed cut-off, but the result is kept in `production_interval_coverage.csv`.

**Disclosure:** the fitted-model target was adopted *after* seeing these simulations, and before any cohort result exists.

**Reporting rule:** single-model intervals are described as "adjusted patient-bootstrap intervals for the models and thresholds fitted in this cohort". They are not evidence about performance in other populations.

## 2. AUROC and AUPRC estimands

**What the AUROC estimate represents:** the probability that a randomly chosen future CHD patient is ranked above a randomly chosen non-CHD patient, by a model produced by *this complete procedure* (tuning included) from about 3,392 patients of the same population. It is an average over possible training sets. It is not the AUROC of one particular final model.

**Why not pool all out-of-fold predictions?** Pooling compares patients scored by *different* models. If one fold's model gives generally higher scores, that shift changes the pooled ranking although no model ranks patients worse. Averaging within folds compares only patients scored by the same model.

**AUPRC** is also averaged within folds. It depends on prevalence, which stratification holds at about 15.2% in every fold. It also runs about 0.01 high at this fold size (section 1).

**Estimate and interval.** Both use the same calculation. The estimate can be read for either target in section 1. The single-model *interval* is claimed only for the fitted models.

**Metrics that pool within a repeat:** Brier score, calibration and threshold metrics use calibrated probabilities, which are meant to share one scale. They are calculated over all 4,240 patients in each repeat, then averaged over repeats.

| Check | Test | Agreement |
|---|---|---|
| Estimate, bootstrap and comparison use the same function and estimand | `test_point_estimate_bootstrap_and_comparison_share_one_estimand` | exact |
| AUROC and AUPRC vs scikit-learn with weights | `test_weighted_metrics_match_scikit_learn` | numerical precision |
| Bootstrap weights vs physically duplicating patients, scored by scikit-learn | `test_bootstrap_weights_equal_literal_resampling` | within 1e-10 |
| The same with heavy ties (2, 5 and 40 distinct scores) | same test | within 1e-10 |

## 3. Comparisons

### Rules fixed in advance

| | Primary | Secondary (3) |
|---|---|---|
| Comparison | scalar gate − MLP | scalar gate − random neighbours, fixed fusion, logistic regression |
| Main interval | Nadeau-Bengio, 95% | Nadeau-Bengio, 98.3% (Bonferroni) |
| p-value | unadjusted, because there is one primary comparison | Holm-adjusted |

- **"Difference supported"** requires an adjusted p below 0.05 **and** an adjusted bootstrap interval of the *paired difference* that excludes 0 on the same side. Otherwise the result is "not established".
- Whether two models' separate intervals overlap is **never** used. Overlap ignores that both models scored the same patients.
- "Difference supported" describes this cohort and procedure. It is not a claim of general or clinical superiority. "Not established" does not mean equal.
- Holm is slightly less strict than the Bonferroni intervals. A comparison can meet the rule while its 98.3% interval includes 0. The Holm p-value decides, and both are reported.
- The primary comparison and the secondary family are controlled separately at 5% each, so the overall error rate across all four can exceed 5%.

### Methods

| Method | Calculation | Main assumptions | Limits |
|---|---|---|---|
| Nadeau-Bengio | d̄ ± t₂₄ × √[(1/25 + 1/4) s²] | equal correlation (0.2) between fold results; roughly normal differences | approximate for repeated k-fold and for AUROC |
| Holm | sort p; multiply by 3, 2, 1; keep increasing; cap at 1 | valid p-values; any dependence allowed | only as good as the p-values |
| Paired bootstrap | same patient weights for both models; recalculate the difference | patients are independent; predictions fixed | too narrow alone, so V_rep is added |

### Complete worked calculation

This uses the real pipeline on 1,500 **artificial** patients with reduced tuning. The numbers say nothing about Framingham. `scripts/show_comparison_calculation.py` recalculates each step without the evaluation module and stops if anything disagrees with the saved table.

```
PRIMARY: scalar_gate minus mlp, level 95.0%
1. AUROC difference in each test fold (rows are repeats)
          fold 0  fold 1  fold 2  fold 3  fold 4
seed 101 -0.0120  0.0148  0.0028 -0.0202 -0.0002
seed 102  0.0040 -0.0046 -0.0006 -0.0022  0.0062
seed 103 -0.0051 -0.0029 -0.0170 -0.0103 -0.0062
seed 104  0.0055 -0.0031  0.0215 -0.0031 -0.0129
seed 105 -0.0070  0.0157  0.0086 -0.0035 -0.0099
2. mean difference                      m   = -0.00167
3. variance of the 25 differences       s^2 = 0.0001008
4. corrected standard error             sqrt((1/25 + 1/4) x s^2) = 0.00541   (uncorrected: 0.00201)
5. t quantile, 24 df                   2.0639
6. Nadeau-Bengio interval               -0.01283 to +0.00949
7. t = -0.308, unadjusted p           0.7604
8. bootstrap variance (200 draws)       0.0000096;  variance between repeats 0.0000169
9. adjusted bootstrap interval          -0.01177 to +0.00843   (z = 1.9600)
   saved table                          -0.01283 to +0.00949; bootstrap (2000 draws) -0.01164 to +0.00830; decision: not established

SECONDARY: scalar_gate minus scalar_gate_random, level 98.3%
1. AUROC difference in each test fold (rows are repeats)
          fold 0  fold 1  fold 2  fold 3  fold 4
seed 101 -0.0024  0.0107  0.0059 -0.0163  0.0155
seed 102 -0.0094  0.0020 -0.0090 -0.0023  0.0016
seed 103  0.0052  0.0011  0.0145  0.0397  0.0088
seed 104  0.0108 -0.0090  0.0297 -0.0133 -0.0139
seed 105  0.0072  0.0280  0.0289  0.0087  0.0008
2. mean difference                      m   = +0.00574
3. variance of the 25 differences       s^2 = 0.0002132
4. corrected standard error             sqrt((1/25 + 1/4) x s^2) = 0.00786   (uncorrected: 0.00292)
5. t quantile, 24 df                   2.5736
6. Nadeau-Bengio interval               -0.01450 to +0.02598
7. t = +0.730, unadjusted p           0.4723
8. bootstrap variance (200 draws)       0.0000147;  variance between repeats 0.0000659
9. adjusted bootstrap interval          -0.01575 to +0.02723   (z = 2.3940)
   saved table                          -0.01450 to +0.02598; bootstrap (2000 draws) -0.01554 to +0.02703; decision: not established

SECONDARY: scalar_gate minus fusion_fixed, level 98.3%
1. AUROC difference in each test fold (rows are repeats)
          fold 0  fold 1  fold 2  fold 3  fold 4
seed 101 -0.0083 -0.0019 -0.0069 -0.0037  0.0023
seed 102 -0.0002  0.0075 -0.0015  0.0013  0.0029
seed 103  0.0011 -0.0039  0.0086 -0.0066 -0.0086
seed 104 -0.0015  0.0033  0.0175 -0.0047 -0.0115
seed 105  0.0028 -0.0203  0.0067 -0.0031  0.0012
2. mean difference                      m   = -0.00110
3. variance of the 25 differences       s^2 = 0.0000556
4. corrected standard error             sqrt((1/25 + 1/4) x s^2) = 0.00402   (uncorrected: 0.00149)
5. t quantile, 24 df                   2.5736
6. Nadeau-Bengio interval               -0.01143 to +0.00924
7. t = -0.273, unadjusted p           0.7872
8. bootstrap variance (200 draws)       0.0000028;  variance between repeats 0.0000055
9. adjusted bootstrap interval          -0.00799 to +0.00580   (z = 2.3940)
   saved table                          -0.01143 to +0.00924; bootstrap (2000 draws) -0.00792 to +0.00573; decision: not established

SECONDARY: scalar_gate minus logreg, level 98.3%
1. AUROC difference in each test fold (rows are repeats)
          fold 0  fold 1  fold 2  fold 3  fold 4
seed 101 -0.0192  0.0208 -0.0026 -0.0241 -0.0096
seed 102 -0.0071 -0.0037 -0.0031 -0.0115  0.0014
seed 103  0.0127  0.0010 -0.0184  0.0092 -0.0067
seed 104  0.0125  0.0169  0.0211 -0.0215 -0.0288
seed 105 -0.0081 -0.0108  0.0027 -0.0012 -0.0077
2. mean difference                      m   = -0.00343
3. variance of the 25 differences       s^2 = 0.0001851
4. corrected standard error             sqrt((1/25 + 1/4) x s^2) = 0.00733   (uncorrected: 0.00272)
5. t quantile, 24 df                   2.5736
6. Nadeau-Bengio interval               -0.02229 to +0.01543
7. t = -0.468, unadjusted p           0.6440
8. bootstrap variance (200 draws)       0.0000165;  variance between repeats 0.0000094
9. adjusted bootstrap interval          -0.01560 to +0.00875   (z = 2.3940)
   saved table                          -0.02229 to +0.01543; bootstrap (2000 draws) -0.01591 to +0.00905; decision: not established

HOLM CORRECTION of the secondary p-values (smallest first)
   scalar_gate - scalar_gate_random: p = 0.4723 x 3 -> adjusted 1.0000
   scalar_gate - logreg: p = 0.6440 x 2 -> adjusted 1.0000
   scalar_gate - fusion_fixed: p = 0.7872 x 1 -> adjusted 1.0000

Every step agrees with tables/comparisons.csv.
```

### Production code

```python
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
```

## 4. Calibration

**Where the parameters come from.** `select()` receives only outer-training patients. It fits P = 1 / (1 + exp(−(a × score + b))) to the inner out-of-fold scores of the chosen setting, and saves a and b in `selection.json`. The selection is then hashed and frozen.

**On the outer test fold.** The refitted model scores each test patient once, and the *saved* a and b convert the score to a probability. Nothing is re-estimated. A known approximation: a and b come from the five inner models but are applied to the refitted model.

**Uncertainty.** The adjusted patient bootstrap recalculates each metric within each repeat for every draw. It does not refit a and b, so uncertainty in the calibration step is included only indirectly.

**Corrected in this review.** The intercept was previously fitted jointly with the slope. It now uses the standard definition, with the slope held at 1 (calibration in the large).

| Check | Independent implementation | Agreement |
|---|---|---|
| Platt parameters, refitted from the saved inner predictions | statsmodels | within 0.002 (small ridge penalty in ours) |
| No test patient among the inner predictions | row identifiers | exact |
| Slope and intercept, plain and bootstrap-weighted | statsmodels GLM (with offset for the intercept) | within 1e-7 |
| Calibration curve points | scikit-learn `calibration_curve` | within 1e-12 |
| Brier score, sensitivity, specificity, PPV, NPV, F1 | scikit-learn | within 1e-12 |
| Known distortions: perfect, overconfident, doubled odds | theoretical values 0 and 1, slope 0.5, intercept −log 2 | within 0.02 |

**A limit on interpretation:** in cross-validation the intercept is close to 0 almost automatically, because training and test folds come from the same cohort with the same event rate. It is not evidence of good calibration elsewhere.

## 5. Pilot and test-fold access

- The pilot calls only `select()`, which is passed outer-training rows. It returns before any code that scores test folds.
- `run_test()` raises an error without a protocol lock matching the code and configuration, and without frozen selections for every model. No lock file exists.
- `test_pilot_produces_no_test_output` confirms that no test prediction, checkpoint or score file is created, and that no test patient appears in the inner predictions.

**Two honest limits**
- The lock prevents accidents. It cannot stop someone who deliberately writes their own lock file.
- A patient in one fold's test set is in another fold's training set. The two pilot folds together therefore use nearly everyone's outcome for training or validation. **The pilot should be used only to find faults and measure runtime, not to choose between methods.** Any design change after it must be recorded.

## 6. Status of real-data work

| Statement | Evidence |
|---|---|
| No version 2 model was trained on the cohort | a search of this machine found no version 2 selection or run file containing the cohort's hash; every version 2 output folder is marked as unverified (artificial) data |
| 105 version 1 runs remain archived | all 594 files match the SHA-256 manifest, in both the folder and the archive sent to the author |
| They are excluded | no script reads that folder; version 2 uses new seeds, new folders and a different file format |
| Their scores were not examined | files were hashed as bytes, never parsed |

The cohort file itself was used for data checks, two descriptive figures and a features-only check of the graph distance.

## 7. Planted bugs

For each bug, a chosen group of relevant tests was run. All failures in that group are listed.

| # | Planted bug | Detected by |
|---|---|---|
| 1 | preprocessing fitted on inner-validation rows too | `test_preprocessing_smote_and_graph_receive_fitting_rows_only[logreg_smote]`<br>`test_preprocessing_smote_and_graph_receive_fitting_rows_only[scalar_gate]` |
| 2 | training includes the inner-validation rows | `test_inner_validation_rows_never_reach_fitting` |
| 3 | final refit uses the test rows | `test_final_refit_uses_outer_training_rows_only` |
| 4 | threshold recomputed on the test fold | `test_thresholds_and_calibration_are_taken_from_the_frozen_selection` |
| 5 | held-out patients act as neighbours | `test_neighbours_are_training_patients_even_with_duplicates[knn]`<br>`test_held_out_patients_do_not_affect_anyone_else[gat]`<br>`test_held_out_patients_do_not_affect_anyone_else[fusion_fixed]`<br>`test_held_out_patients_do_not_affect_anyone_else[fusion_global]`<br>`test_held_out_patients_do_not_affect_anyone_else[fusion_concat]`<br>`test_held_out_patients_do_not_affect_anyone_else[scalar_gate]`<br>`test_held_out_patients_do_not_affect_anyone_else[feature_gate]`<br>`test_held_out_patients_do_not_affect_anyone_else[scalar_gate_iterative]` |
| 6 | GAT output is discarded before the classifier | `test_forward_pass_and_gradients[fusion_fixed]`<br>`test_forward_pass_and_gradients[fusion_global]`<br>`test_forward_pass_and_gradients[fusion_concat]`<br>`test_forward_pass_and_gradients[scalar_gate]`<br>`test_forward_pass_and_gradients[feature_gate]`<br>`test_forward_pass_and_gradients[scalar_gate_random]`<br>`test_forward_pass_and_gradients[scalar_gate_none]`<br>`test_forward_pass_and_gradients[scalar_gate_iterative]`<br>`test_neighbour_information_reaches_the_prediction[fusion_fixed]`<br>`test_neighbour_information_reaches_the_prediction[fusion_global]`<br>`test_neighbour_information_reaches_the_prediction[fusion_concat]`<br>`test_neighbour_information_reaches_the_prediction[scalar_gate]`<br>`test_neighbour_information_reaches_the_prediction[feature_gate]`<br>`test_neighbour_information_reaches_the_prediction[scalar_gate_random]`<br>`test_neighbour_information_reaches_the_prediction[scalar_gate_iterative]`<br>`test_planted_graph_signal_is_recovered[fusion_fixed]`<br>`test_planted_graph_signal_is_recovered[fusion_global]`<br>`test_planted_graph_signal_is_recovered[fusion_concat]`<br>`test_planted_graph_signal_is_recovered[scalar_gate]`<br>`test_planted_graph_signal_is_recovered[feature_gate]` |
| 7 | protocol lock is ignored | `test_test_folds_are_locked` |
| 8 | changed selection accepted after freezing | `test_test_folds_are_locked` |
| 9 | bootstrap treats repeats as different patients | `test_repeating_predictions_does_not_shrink_the_bootstrap` |
| 10 | SMOTE invents category values | `test_smote_keeps_real_rows_and_valid_categories` |

## 8. Tests changed during Gate 2

| Test | What happened | Change | Was the check weakened? |
|---|---|---|---|
| `test_forward_pass_and_gradients[bilstm_t1]` | failed: recurrent and attention weights had zero gradient | with one time step these weights cannot matter; the test now requires *exactly zero* there and non-zero elsewhere | No; exception is explicit |
| `test_final_pipeline_end_to_end` | failed on a real plotting bug, and was too slow with 20 models | **code** fixed; reduced to 6 models | Coverage moved to a new test that runs all 20 models |
| whole suite | first run did not finish: parallel tests competed for CPU threads | one thread per process | No |
| `test_preprocessing_smote_and_graph_receive_fitting_rows_only` | a planted bug was not detected | new test added | Strengthened |
| `test_bootstrap_intervals_are_centred_on_the_estimate` | not a failure; the interval method changed | replaced by `test_adjusted_interval_is_centred_and_adds_repeat_variance` | Replaced |
| `test_weighted_metrics_match_scikit_learn` | not a failure; intercept definition changed | calibration part moved to a stricter statsmodels test | Strengthened |
| `test_corrected_interval_holm_and_wording` | not a failure; wording changed | now also forbids "superior" and "better" | Strengthened |

## 9. Reproduce

```
python -m pytest -v -n auto -W ignore tests
python scripts/check_tests_catch_leaks.py /tmp/planted
python -W ignore scripts/check_interval_coverage.py --sims 600        # compares candidate methods
python -W ignore scripts/check_production_intervals.py --cohorts 400  # production functions, paired differences
python -W ignore scripts/check_threshold_intervals.py --cohorts 200   # production functions, all metrics
```

Simulation code is in the three `check_*interval*.py` scripts. Results: `interval_coverage.csv`, `production_interval_coverage.csv` and `threshold_interval_coverage.csv`.

The simulations and the worked example ran on earlier commits of this review. Later commits changed only wording and moved the calibration fit into its own function; the calculations are the same.

## Appendix: all tests

| # | Test | Added in this review | Result |
|---|---|---|---|
| 1 | `test_adjusted_interval_is_centred_and_adds_repeat_variance` |  | passed |
| 2 | `test_bootstrap_weights_equal_literal_resampling[2]` | yes | passed |
| 3 | `test_bootstrap_weights_equal_literal_resampling[40]` | yes | passed |
| 4 | `test_bootstrap_weights_equal_literal_resampling[5]` | yes | passed |
| 5 | `test_bootstrap_weights_equal_literal_resampling[None]` | yes | passed |
| 6 | `test_brier_and_threshold_metrics_match_scikit_learn` | yes | passed |
| 7 | `test_calibration_matches_statsmodels_and_scikit_learn` | yes | passed |
| 8 | `test_calibration_metrics_recover_known_distortion` | yes | passed |
| 9 | `test_corrected_interval_holm_and_wording` |  | passed |
| 10 | `test_each_patient_is_tested_once_per_repeat` |  | passed |
| 11 | `test_every_model_completes_selection_and_testing[bilstm_t1]` |  | passed |
| 12 | `test_every_model_completes_selection_and_testing[bilstm_t5]` |  | passed |
| 13 | `test_every_model_completes_selection_and_testing[feature_gate]` |  | passed |
| 14 | `test_every_model_completes_selection_and_testing[fusion_concat]` |  | passed |
| 15 | `test_every_model_completes_selection_and_testing[fusion_fixed]` |  | passed |
| 16 | `test_every_model_completes_selection_and_testing[fusion_global]` |  | passed |
| 17 | `test_every_model_completes_selection_and_testing[gat]` |  | passed |
| 18 | `test_every_model_completes_selection_and_testing[grad_boosting]` |  | passed |
| 19 | `test_every_model_completes_selection_and_testing[logreg]` |  | passed |
| 20 | `test_every_model_completes_selection_and_testing[logreg_iterative]` |  | passed |
| 21 | `test_every_model_completes_selection_and_testing[logreg_none]` |  | passed |
| 22 | `test_every_model_completes_selection_and_testing[logreg_smote]` |  | passed |
| 23 | `test_every_model_completes_selection_and_testing[mlp]` |  | passed |
| 24 | `test_every_model_completes_selection_and_testing[mlp_none]` |  | passed |
| 25 | `test_every_model_completes_selection_and_testing[mlp_smote]` |  | passed |
| 26 | `test_every_model_completes_selection_and_testing[random_forest]` |  | passed |
| 27 | `test_every_model_completes_selection_and_testing[scalar_gate]` |  | passed |
| 28 | `test_every_model_completes_selection_and_testing[scalar_gate_iterative]` |  | passed |
| 29 | `test_every_model_completes_selection_and_testing[scalar_gate_none]` |  | passed |
| 30 | `test_every_model_completes_selection_and_testing[scalar_gate_random]` |  | passed |
| 31 | `test_final_pipeline_end_to_end` |  | passed |
| 32 | `test_final_refit_uses_outer_training_rows_only` |  | passed |
| 33 | `test_forward_pass_and_gradients[bilstm_t1]` |  | passed |
| 34 | `test_forward_pass_and_gradients[bilstm_t5]` |  | passed |
| 35 | `test_forward_pass_and_gradients[feature_gate]` |  | passed |
| 36 | `test_forward_pass_and_gradients[fusion_concat]` |  | passed |
| 37 | `test_forward_pass_and_gradients[fusion_fixed]` |  | passed |
| 38 | `test_forward_pass_and_gradients[fusion_global]` |  | passed |
| 39 | `test_forward_pass_and_gradients[gat]` |  | passed |
| 40 | `test_forward_pass_and_gradients[mlp]` |  | passed |
| 41 | `test_forward_pass_and_gradients[mlp_none]` |  | passed |
| 42 | `test_forward_pass_and_gradients[mlp_smote]` |  | passed |
| 43 | `test_forward_pass_and_gradients[scalar_gate]` |  | passed |
| 44 | `test_forward_pass_and_gradients[scalar_gate_iterative]` |  | passed |
| 45 | `test_forward_pass_and_gradients[scalar_gate_none]` |  | passed |
| 46 | `test_forward_pass_and_gradients[scalar_gate_random]` |  | passed |
| 47 | `test_fusion_rules_share_starting_weights_and_can_learn` |  | passed |
| 48 | `test_graph_construction_cannot_receive_labels` |  | passed |
| 49 | `test_graph_layer_matches_a_direct_calculation` |  | passed |
| 50 | `test_held_out_patients_do_not_affect_anyone_else[feature_gate]` |  | passed |
| 51 | `test_held_out_patients_do_not_affect_anyone_else[fusion_concat]` |  | passed |
| 52 | `test_held_out_patients_do_not_affect_anyone_else[fusion_fixed]` |  | passed |
| 53 | `test_held_out_patients_do_not_affect_anyone_else[fusion_global]` |  | passed |
| 54 | `test_held_out_patients_do_not_affect_anyone_else[gat]` |  | passed |
| 55 | `test_held_out_patients_do_not_affect_anyone_else[scalar_gate]` |  | passed |
| 56 | `test_held_out_patients_do_not_affect_anyone_else[scalar_gate_iterative]` |  | passed |
| 57 | `test_held_out_patients_do_not_affect_anyone_else[scalar_gate_none]` |  | passed |
| 58 | `test_held_out_patients_do_not_affect_anyone_else[scalar_gate_random]` |  | passed |
| 59 | `test_holm_matches_statsmodels` | yes | passed |
| 60 | `test_inner_validation_rows_never_reach_fitting` |  | passed |
| 61 | `test_missing_cigarettes_use_smokers_only` |  | passed |
| 62 | `test_mixed_distance_matches_its_definition` |  | passed |
| 63 | `test_neighbour_information_reaches_the_prediction[feature_gate]` |  | passed |
| 64 | `test_neighbour_information_reaches_the_prediction[fusion_concat]` |  | passed |
| 65 | `test_neighbour_information_reaches_the_prediction[fusion_fixed]` |  | passed |
| 66 | `test_neighbour_information_reaches_the_prediction[fusion_global]` |  | passed |
| 67 | `test_neighbour_information_reaches_the_prediction[gat]` |  | passed |
| 68 | `test_neighbour_information_reaches_the_prediction[scalar_gate]` |  | passed |
| 69 | `test_neighbour_information_reaches_the_prediction[scalar_gate_iterative]` |  | passed |
| 70 | `test_neighbour_information_reaches_the_prediction[scalar_gate_none]` |  | passed |
| 71 | `test_neighbour_information_reaches_the_prediction[scalar_gate_random]` |  | passed |
| 72 | `test_neighbours_are_training_patients_even_with_duplicates[knn]` |  | passed |
| 73 | `test_neighbours_are_training_patients_even_with_duplicates[random]` |  | passed |
| 74 | `test_network_can_overfit_a_small_sample[bilstm_t1]` |  | passed |
| 75 | `test_network_can_overfit_a_small_sample[bilstm_t5]` |  | passed |
| 76 | `test_network_can_overfit_a_small_sample[feature_gate]` |  | passed |
| 77 | `test_network_can_overfit_a_small_sample[fusion_concat]` |  | passed |
| 78 | `test_network_can_overfit_a_small_sample[fusion_fixed]` |  | passed |
| 79 | `test_network_can_overfit_a_small_sample[fusion_global]` |  | passed |
| 80 | `test_network_can_overfit_a_small_sample[gat]` |  | passed |
| 81 | `test_network_can_overfit_a_small_sample[mlp]` |  | passed |
| 82 | `test_network_can_overfit_a_small_sample[mlp_none]` |  | passed |
| 83 | `test_network_can_overfit_a_small_sample[mlp_smote]` |  | passed |
| 84 | `test_network_can_overfit_a_small_sample[scalar_gate]` |  | passed |
| 85 | `test_network_can_overfit_a_small_sample[scalar_gate_iterative]` |  | passed |
| 86 | `test_network_can_overfit_a_small_sample[scalar_gate_none]` |  | passed |
| 87 | `test_network_can_overfit_a_small_sample[scalar_gate_random]` |  | passed |
| 88 | `test_outer_test_patients_cannot_influence_selection[grad_boosting]` |  | passed |
| 89 | `test_outer_test_patients_cannot_influence_selection[logreg_smote]` |  | passed |
| 90 | `test_outer_test_patients_cannot_influence_selection[scalar_gate]` |  | passed |
| 91 | `test_outer_test_patients_cannot_influence_selection[scalar_gate_iterative]` |  | passed |
| 92 | `test_paired_bootstrap_matches_an_explicit_loop` | yes | passed |
| 93 | `test_pilot_produces_no_test_output` |  | passed |
| 94 | `test_planted_graph_signal_is_invisible_without_a_graph[mlp]` |  | passed |
| 95 | `test_planted_graph_signal_is_invisible_without_a_graph[scalar_gate_none]` |  | passed |
| 96 | `test_planted_graph_signal_is_recovered[feature_gate]` |  | passed |
| 97 | `test_planted_graph_signal_is_recovered[fusion_concat]` |  | passed |
| 98 | `test_planted_graph_signal_is_recovered[fusion_fixed]` |  | passed |
| 99 | `test_planted_graph_signal_is_recovered[fusion_global]` |  | passed |
| 100 | `test_planted_graph_signal_is_recovered[gat]` |  | passed |
| 101 | `test_planted_graph_signal_is_recovered[scalar_gate]` |  | passed |
| 102 | `test_platt_parameters_come_from_inner_predictions_only` | yes | passed |
| 103 | `test_point_estimate_bootstrap_and_comparison_share_one_estimand` | yes | passed |
| 104 | `test_preprocessing_is_learned_from_training_rows_only[iterative]` |  | passed |
| 105 | `test_preprocessing_is_learned_from_training_rows_only[simple]` |  | passed |
| 106 | `test_preprocessing_smote_and_graph_receive_fitting_rows_only[logreg_smote]` |  | passed |
| 107 | `test_preprocessing_smote_and_graph_receive_fitting_rows_only[scalar_gate]` |  | passed |
| 108 | `test_random_labels_score_at_chance[logreg_smote]` |  | passed |
| 109 | `test_random_labels_score_at_chance[scalar_gate]` |  | passed |
| 110 | `test_repeating_predictions_does_not_shrink_the_bootstrap` |  | passed |
| 111 | `test_resume_is_guarded` |  | passed |
| 112 | `test_same_seed_gives_identical_files_and_checkpoints_reload[bilstm_t5]` |  | passed |
| 113 | `test_same_seed_gives_identical_files_and_checkpoints_reload[random_forest]` |  | passed |
| 114 | `test_same_seed_gives_identical_files_and_checkpoints_reload[scalar_gate]` |  | passed |
| 115 | `test_smote_keeps_real_rows_and_valid_categories` |  | passed |
| 116 | `test_test_folds_are_locked` |  | passed |
| 117 | `test_thresholds_and_calibration_are_taken_from_the_frozen_selection` |  | passed |
| 118 | `test_weighted_metrics_match_scikit_learn` |  | passed |
| 119 | `test_wrong_file_or_missing_labels_stop_the_run` |  | passed |
