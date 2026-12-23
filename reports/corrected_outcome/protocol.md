# Framingham protocol with the corrected outcome

**Status: DRAFT, superseded in part by the new master plan. Not frozen; no lock file exists.** *Open point:* the plan forbids counting patients of unknown status as negative; section 3 still does so for 16 patients and must be revised. No model has been trained on the corrected outcome. If approved, it replaces `reports/pre_final/proposed_final_protocol.md`, which is kept as history.

Settings: `configs/framingham_corrected.yaml`. Everything outside its `dataset` section is identical to the approved Gate 1 to 3 design, and a test enforces this.

## 1. Question (unchanged)

Among people without CHD at baseline, does fusing a patient-similarity graph with a patient encoder through a scalar gate predict ten-year CHD better than the same encoder without the graph?

This is a **methods comparison in one altered teaching cohort**. It is not evidence of clinical performance or of generalisation to other populations.

## 2. Data

| Item | Rule |
|---|---|
| Source | the authors' Kaggle CSV, unchanged (`dataset_record.json`) |
| Working file | the same CSV plus two columns, `CHD10_corrected` and `CHD10_status`; private |
| Patients | 4,240, one baseline record each, no CHD at baseline |
| Predictors | the same 15 baseline variables |
| Origin of the event fields | the public copy of the BioLINCC teaching data used in the label audit, because the CSV has no event fields; linked row by row (`linkage_report.md`) |

## 3. Outcome (changed)

**CHD within ten years: `ANYCHD == 1 AND TIMECHD <= 3650`.**

| Group | Patients | Original label | Corrected |
|---|---|---|---|
| CHD within ten years | 379 | 1 | **1** |
| Died within ten years without CHD | 249 | 1 | 0 |
| CHD follow-up ended early, status at ten years unknown | 16 | 1 | 0 |
| CHD after ten years | 667 | 0 | 0 |
| No CHD at ten years | 2,929 | 0 | 0 |

Two choices need to be stated in the paper:

- **Early deaths count as "no CHD".** The question is who *develops* CHD within ten years. *Sensitivity analysis:* score the same models without the early deaths and the unknown group.
- **The 16 unknown patients count as "no CHD".** If all had developed CHD, the rate would be 9.3% instead of 8.9%. *Sensitivity analysis:* score without them. This replaces the weighting proposed earlier, which is not worthwhile for 0.4% of patients.

These analyses change only which test patients are scored. Models are not retrained.

## 4. What the lower event rate changes

| | Original label | Corrected |
|---|---|---|
| Events | 644 (15.2%) | **379 (8.9%)** |
| Patients without an event, per event | 5.6 | **10.2** |
| Events per outer test fold | about 129 | **75 to 76** |
| Events per inner validation fold | about 103 | **60 to 61** |
| Events in each inner fitting set | about 412 | **242 to 244** |

**Class imbalance.** Class weighting stays the main method and adapts to the training fold. "None" and SMOTE stay as comparisons. Weighting and SMOTE inflate raw risks, so the calibration learned in the inner folds matters more; a new test checks that it restores the true rate.

**Stratification.** Outer and inner folds are stratified on the corrected outcome. Early deaths are not balanced (33 to 61 per test fold). They are not stratified on, because the status column must play no part in modelling.

**Metrics**

| Metric | Role |
|---|---|
| AUROC | primary, unchanged; does not depend on the event rate |
| AUPRC | always shown beside its no-skill value, **0.089** |
| Brier score | shown beside the value for a constant prediction, **0.081** |
| Calibration slope and intercept | unchanged |
| Sensitivity, specificity, PPV, NPV at 80% sensitivity and 80% specificity | unchanged; PPV will be low because CHD is rare |
| F1 | reported, but not comparable with results from the original label |
| Accuracy | **not in the results tables:** flagging nobody is already 91.1% accurate |

## 5. Statistical power

Simulated cohorts, planned comparison test, 400 cohorts per rate (`power.json`):

| True AUROC difference | Power, original event rate | Power, corrected event rate |
|---|---|---|
| 0.010 | 29% | 18% |
| 0.015 | 68% | 37% |
| **0.020** | 88% | **60%** |
| 0.025 | 97% | 80% |
| 0.030 | 99% | 93% |

| | Original | Corrected |
|---|---|---|
| Difference detected with 80% power, primary comparison | 0.018 | **0.026** |
| Same, strictest step of the three secondary comparisons | 0.021 | **0.030** |

- **Consequence:** a true difference of 0.02 would be missed about 4 times in 10. A result of "not established" will **not** mean that the methods are equal.
- More repeats would hardly help, because the number of patients with CHD is the limit.
- **Limits of this calculation:** it uses logistic regression and boosting, not the two networks. It omits the second condition of the decision rule, so it is slightly optimistic. Error is about ±2.5 points.

**Rule fixed in advance:** the paper will state this limit whatever the results are. 0.02 stays a descriptive benchmark, never "clinically meaningful".

## 6. Intervals at the corrected event rate

**Not completed.** The simulation at the 8.9% event rate was stopped when the work plan changed. The coverage figures in `docs/` were obtained at about 14% events and must not be assumed to hold here.

## 7. Unchanged

| Part | Rule |
|---|---|
| Evaluation | 5 outer folds × 5 repeats, 5 inner folds; all selection frozen before any test fold is scored |
| Primary comparison | scalar gate vs MLP |
| Secondary | scalar gate vs random neighbours, fixed fusion, logistic regression; Holm correction |
| Decision rule | adjusted p < 0.05 **and** the paired bootstrap interval excludes 0 on the same side |
| Models and search ranges | the same 20 models; see the open decision below |
| Preprocessing, SMOTE and graph | learned from training patients only |
| Temporal modelling | **none is claimed:** each patient has one record. The Bi-LSTM on copied records is an exploratory supplement |

**Open decision D1.** The network in the original paper joins the GAT to a Bi-LSTM. It is not among the 20 models: the approved design uses an MLP in its place and tests the Bi-LSTM alone. *Recommended:* add the original network as two exploratory models, with 5 copies and with 1 copy of the record. The primary and secondary comparisons would stay the same. Nothing has been added yet.

## 8. Safeguards added

- The loader accepts only the exact corrected file, identified by its hash.
- The original label, the status column and 16 other fields known only after baseline are refused as predictors.
- The file is refused if the two labels differ for any reason the audit did not document.
- A protocol using the original label cannot be frozen or tested.

## 9. Steps

| Step | Needs |
|---|---|
| 1. Approve this protocol and decide D1 | **the authors, now** |
| 1b. If D1 is accepted: implement and test the two models on artificial data | step 1 |
| 2. Validation-only pilot on the corrected outcome, same scope as Gate 3 (6 models, 2 folds), new output folder | step 1 |
| 3. Review the pilot as a technical check; it may not change the design | authors |
| 4. Freeze the protocol, create `experiment/framingham-final` | written approval |
| 5. Full run; test folds scored once | step 4 |

Publication permission is a separate, unresolved question (`changes_report.md`, section 5). It does not block steps 1 to 3. Settling it before step 5 is advisable, so that the final run is not wasted.
