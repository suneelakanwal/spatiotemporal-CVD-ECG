# Framingham experiment: design

Status: **for review. No model has been trained on the cohort.** Settings are in `configs/framingham.yaml`.

## 1. Question

Does a patient-similarity graph, or repeating a static record through a Bi-LSTM, improve 10-year CHD prediction over simple models when no information leaks from held-out patients?

A negative answer is a valid result and will be reported.

## 2. Dataset (checked)

| Property | Value |
|---|---|
| Patients | 4,240, one row each, no duplicate rows |
| Label | `TenYearCHD`: 644 events (15.2%), 3,596 without |
| Predictors | 15, all measured once |
| Complete records | 3,658; the other 582 patients have at least one missing value |
| SHA-256 | `2c0e57dc0361b420becf1facec0a054af06c420eae0ae2faf0fdc8591fadb018` |

Missing values: glucose 388, education 105, BPMeds 53, totChol 50, cigsPerDay 29, BMI 19, heartRate 1. Column ranges are plausible, systolic always exceeds diastolic pressure, and no non-smoker has a cigarette count.

The loader stops if columns, row count, events, missing counts or key means differ. It never generates data or labels.

**Limits of this file**
- One measurement per patient, so it contains no temporal information.
- No event times or censoring, so this is classification, not survival analysis.
- No field for existing CHD at baseline, so its absence cannot be confirmed.
- Only 25 patients had a prior stroke (4 to 7 per test fold in the folds checked). No separate claims will be made for them.

## 3. Split

Stratified 5-fold cross-validation, repeated with 5 seeds: 25 test folds per model.

| Part | Patients | Events | Use |
|---|---|---|---|
| Inner training | 2,713 | 412 or 413 | fit preprocessing and models |
| Inner validation | 679 | 103 | tuning, early stopping, calibration, threshold |
| Outer test | 848 | 128 or 129 | scored once |

All models use the same splits. Row indices are saved with every run.

## 4. Preprocessing (fitted on inner training only)

| Variables | Missing values | Scaling |
|---|---|---|
| cigsPerDay | median of patients with the same smoking status | z-score |
| Other continuous | median | z-score |
| Education (ordinal), binary | most frequent value | z-score |

All 29 missing `cigsPerDay` values belong to smokers. A plain median would set them to 0 cigarettes per day.

No engineered features and no outlier removal.

## 5. Class imbalance

Main models use class weights. No weighting and SMOTE are compared separately, on logistic regression and the MLP. SMOTE (SMOTENC) is applied to inner-training rows only. Synthetic patients never become graph nodes.

## 6. Graph

- Each patient receives messages from the k most similar **inner-training** patients (Euclidean distance on scaled predictors) and from themselves. k is 5, 10 or 20, chosen on validation.
- Held-out patients never send messages, so they cannot affect training patients or each other.
- Labels are never used to build the graph.

## 7. Models

| Group | Models |
|---|---|
| Baselines | logistic regression, random forest, gradient boosting |
| Single encoders | MLP; 2-layer, 4-head GAT |
| Fusion of GAT and MLP | concatenation; fixed weights (1, 1); trainable scalars; softmax gate per patient |
| Repetition ablation | Bi-LSTM with attention on 1, 3, 5 or 10 copies of the record |
| Imbalance ablation | logistic regression and MLP, each with no weighting and with SMOTE |

Proposed model: **`fusion_gate`**, named before any results. The Bi-LSTM is only an ablation, because copies of one record are not observations over time.

Networks use 32 hidden units, dropout 0.3 and AdamW (learning rate 0.003), for up to 300 epochs with early stopping on validation loss (patience 30). Every model has a small tuning grid, scored by validation AUROC.

## 8. Metrics

- **Primary:** AUROC, averaged over the 25 test folds.
- **Secondary:** AUPRC (chance level 0.152), sensitivity, specificity, precision, F1, balanced accuracy, Brier score, calibration error.
- **Accuracy** is reported but not used for conclusions: predicting "no CHD" for everyone scores 84.8%.
- **Threshold:** maximises sensitivity + specificity on validation.
- **Calibration:** Platt scaling fitted on validation.

**Uncertainty:** 95% intervals from 2,000 patient bootstrap samples. Seven comparisons, listed in the configuration, use the Nadeau-Bengio corrected t-test for repeated cross-validation with Holm correction.

**Precision to expect:** with 644 events, one model's AUROC has a 95% margin of roughly ±0.02 (Hanley-McNeil, assuming AUROC 0.72). Paired comparisons can be tighter, but very small gains cannot be demonstrated here.

## 9. What is saved

Each run saves its split, predictions, chosen settings, threshold, training history (networks), checkpoint, preprocessing objects, data and configuration hashes, and package versions. Tables are computed from saved predictions only. Interrupted experiments resume, and mixing configurations or data files stops with an error.

## 10. Later Framingham stages

Result figures (ROC, calibration, confusion matrix), explanations, subgroup performance by sex and age, and engineered features as a sensitivity analysis.
