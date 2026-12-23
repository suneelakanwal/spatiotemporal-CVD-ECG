# Gate 3 pilot execution report

**Result: the pipeline works on the real cohort.** All six models completed on both outer folds, with no failures. A complete repeat gave identical results. No outer-test prediction or score was produced.

**This is an engineering check.** It is not evidence of clinical performance, of generalisability, or that any method is better than another. Inner-validation scores exist in the private output folder but are deliberately not reported or compared.

## 1. What was run

| Item | Value |
|---|---|
| Code | commit `2beffbf721078074f8fd0eb71da7f18d66dae6aa`, from a clean separate checkout |
| Tests on that exact commit | 119 of 119 passed, repeated before the pilot |
| Command | `scripts/run_framingham.py pilot`, unmodified |
| Data | SHA-256 `2c0e57dc0361b420…` |
| Splits | seed 101, outer folds 0 and 1, five inner folds each |
| Started | 2026-12-23T15:06:55+00:00 |
| Exit code | 0 |

## 2. Execution stages

| Stage | Result |
|---|---|
| 1. Data loading | pass: 4,240 patients, 644 events |
| 2. Folds | pass: `split_integrity_report.md` |
| 3. Preprocessing | pass: `preprocessing_audit.md` |
| 4. Inner model selection | 12 of 12 selections, 290 fits |
| 5. Calibration and thresholds | pass: section 4 |
| 6. Diagnostics | pass: section 3 |

## 3. Models

| Model | Outer fold | Fits completed | Convergence | Setting selected by the frozen rule |
|---|---|---|---|---|
| logreg | 0 | 25 of 25 | at most 13 iterations | `C 0.01` |
| logreg | 1 | 25 of 25 | at most 12 iterations | `C 0.01` |
| grad_boosting | 0 | 30 of 30 | fixed 200 rounds | `learning_rate 0.02, max_leaf_nodes 4` |
| grad_boosting | 1 | 30 of 30 | fixed 200 rounds | `learning_rate 0.02, max_leaf_nodes 4` |
| mlp | 0 | 20 of 20 | stopped early in every fit; refit length 41 epochs | `dropout 0.2, weight_decay 0.01` |
| mlp | 1 | 20 of 20 | stopped early in every fit; refit length 57 epochs | `dropout 0.2, weight_decay 0.0001` |
| gat | 0 | 30 of 30 | stopped early in every fit; refit length 49 epochs | `metric gower, k 5, dropout 0.3, weight_decay 0.001` |
| gat | 1 | 30 of 30 | stopped early in every fit; refit length 46 epochs | `metric gower, k 10, dropout 0.3, weight_decay 0.001` |
| fusion_fixed | 0 | 20 of 20 | stopped early in every fit; refit length 42 epochs | `dropout 0.5, weight_decay 0.01, metric gower, k 5` |
| fusion_fixed | 1 | 20 of 20 | stopped early in every fit; refit length 22 epochs | `dropout 0.2, weight_decay 0.0001, metric gower, k 10` |
| scalar_gate | 0 | 20 of 20 | stopped early in every fit; refit length 33 epochs | `dropout 0.2, weight_decay 0.01, metric gower, k 5` |
| scalar_gate | 1 | 20 of 20 | stopped early in every fit; refit length 65 epochs | `dropout 0.2, weight_decay 0.01, metric gower, k 10` |

- No network reached the 300-epoch limit.
- **Scalar gate:** the average graph weight was 0.48 and 0.53, with SD 0.07 and 0.12 between patients. No patient's gate was stuck at 0 or 1, so the gate is working. This does not show that the graph helps.
- **Settings at the edge of the search range:** grad_boosting fold 0 (learning_rate); grad_boosting fold 1 (learning_rate); gat fold 0 (k). The range is **not** changed because of this. Doing so would be tuning on pilot results.

## 4. Calibration and thresholds

The frozen rules were applied to inner-validation predictions only.

| Check | Result over the 12 selections |
|---|---|
| Sensitivity at the 80% sensitivity threshold | 80.00% to 80.04% |
| Specificity at the 80% specificity threshold | 80.01% to 80.01% |
| Mean calibrated risk minus event rate | at most 0.00007 |
| Thresholds in a valid order | all |

These values are close to target **by construction**, because the thresholds were chosen on the same predictions. They show that the rule was applied correctly, not how it performs on new patients.

## 5. Runtime and memory

| Model | Seconds, fold 0 / 1 | Seconds per fit | Peak memory of one process (MB) |
|---|---|---|---|
| logreg | 1 / 1 | 0.02 | 653 |
| grad_boosting | 4 / 4 | 0.14 | 658 |
| mlp | 6 / 12 | 0.46 | 822 |
| gat | 196 / 214 | 6.84 | 948 |
| fusion_fixed | 55 / 89 | 3.60 | 890 |
| scalar_gate | 58 / 124 | 4.56 | 892 |

- **Total:** 6.1 minutes on 4 cores (13 core-minutes).
- **Peak memory of all processes:** at most 4.1 GB.
- **Full experiment:** the artificial-data pilot took 9.7 minutes, so real data ran in 63% of that time. Scaling the earlier 3.5 to 4 hours gives **roughly 2.5 hours**. This is an estimate, since 14 of the 20 models have not been timed on real data.

## 6. Evidence that outer-test results were not accessed

| Evidence | Finding |
|---|---|
| The selection function is given outer-training rows only | by design, and confirmed by the observer in all 12 repeats |
| Outer-test patients transformed, fitted or scored | 0 |
| Files a test evaluation would create (test predictions, checkpoints, run records, frozen selections) | none among the 37 pilot files |
| Calls to the test-scoring code | none in the 12 observed repeats, which would have stopped; the pilot itself exits before that code |
| Starting the final stage without a frozen protocol | refused with an error, before the data were loaded |
| Protocol lock file | does not exist |

**What this cannot exclude:** the full data file is loaded in order to make the splits, so test patients are in the computer's memory. The evidence shows that they were not used in their own fold.

## 7. Reproducibility

Each of the 12 selections was repeated in a separate process. Chosen settings, candidate scores, calibration, thresholds and prediction files were **identical**. This was on the same machine and package versions. Other hardware may give small differences.

## 8. Statistical rules

No interval, p-value or model comparison was calculated. The Gate 2 rules remain in force:

- Single-model intervals describe only the models fitted in this cohort.
- Coverage was simulated for logistic regression and boosting, not for graph networks. No validated 95% coverage is claimed for graph networks.

## 9. For review: proposals, none applied

| # | Proposal | Type | Why |
|---|---|---|---|
| 1 | Fix exact package versions (listed in `reproducibility_manifest.json`) before freezing | engineering | `requirements.txt` allows newer versions, which could change results or stop working |
| 2 | Resolve data licence and suitability for publication | **authors' decision** | `data_integrity_report.md`, section 1 |
| 3 | Mention the link between missing BMI and CHD as a limitation | reporting | no change to the method |

**No methodological change is needed for the pipeline to run.** Stopped here for review.
