# Framingham experiment: revised design (version 2)

**Status:** Gate 1 approved with refinements, which are included here. Gate 2 (implementation and synthetic tests) is ready for review: see `GATE2_TEST_REPORT.md`. **No version 2 model has been trained on the cohort.**

A version 1 run was stopped at 105 of 425 runs. It is archived as superseded, was never scored, and is excluded from all new results. The audit trail is `superseded/framingham_v1_manifest.json`.

## 1. Research questions

| # | Question | Comparison (AUROC) | Role |
|---|---|---|---|
| Q1 | Does the patient graph improve on the patient's own features? | scalar gate vs MLP | **Primary** |
| Q2 | If so, is it because the neighbours are *similar*? | scalar gate vs the same model with random neighbours | Secondary |
| Q3 | Does a learned gate improve on fixed weights? | scalar gate vs fixed (1, 1) | Secondary |
| Q4 | Does the full model improve on a simple one? | scalar gate vs logistic regression | Secondary |

All other comparisons are exploratory and labelled that way.

**A prior expectation to state in the paper:** the graph is computed from the same 15 predictors the MLP already sees. It adds no new measurement about a patient. It can only help by smoothing over similar patients, so no gain is a realistic outcome.

## 2. Changes from version 1

| Finding | Evidence | Change |
|---|---|---|
| Euclidean distance on z-scores lets rare binary variables dominate the graph | A prior stroke is worth 13 standard deviations. For all 25 stroke patients, **all 15 nearest neighbours were also stroke patients** | A mixed-type distance becomes the default; z-score Euclidean remains a candidate |
| One validation split of 679 patients (103 events) is a noisy basis for tuning | small sample | Nested cross-validation |
| The patient bootstrap can be too narrow for comparing models | simulation, section 5.4 | Corrected interval for comparisons |
| No test that *similarity* matters | none in version 1 | Random-neighbour and no-neighbour controls |

## 3. Dataset (verified on the file)

4,240 patients, one row each, no duplicates; 644 events (15.2%); 15 predictors measured once. SHA-256 `2c0e57dc0361b420becf1facec0a054af06c420eae0ae2faf0fdc8591fadb018`.

| Predictor | Meaning* | Missing |
|---|---|---|
| male, age, education (1 to 4) | demographics | education 105 |
| currentSmoker, cigsPerDay | smoking | cigsPerDay 29 |
| BPMeds, prevalentStroke, prevalentHyp, diabetes | history and treatment | BPMeds 53 |
| totChol, glucose | blood tests (mg/dL) | totChol 50, glucose 388 |
| sysBP, diaBP, heartRate, BMI | examination | heartRate 1, BMI 19 |

*Meanings and units follow the usual public description of this dataset. The file has no data dictionary, so please confirm them against your source.

**Consistency checks**
- Every patient with diabetes = 0 has glucose of 163 or below.
- All patients on BP medication are marked hypertensive.
- 318 patients have a reading of at least 140/90 but `prevalentHyp` = 0, so that variable is not a simple threshold on the recorded pressure. It is left unchanged.
- Strong correlations (0.62 to 0.78): sysBP with diaBP, hypertension with both pressures, smoking with cigarettes, diabetes with glucose.

**Limits:** no follow-up times, no field for existing CHD at baseline, and no repeated measurements.

### Missing data

- 582 patients (13.7%) have a missing value: 521 have one, 59 have two and 2 have three.
- **cigsPerDay: verified.** All 29 missing values belong to current smokers. The overall median is 0, which would contradict their smoking status. The median among smokers is 20.
- **Blood tests are often missing together:** 40 of the 50 patients without cholesterol also lack glucose, which suggests a missing blood sample. Patients without glucose are less often male (30% vs 44%).
- Missingness is therefore related to other variables. Whether it also depends on the unseen values cannot be tested from this file.

| Variable | Rule, fitted on training patients only |
|---|---|
| cigsPerDay | median of patients with the same smoking status |
| other continuous | median |
| education, binary | most frequent value |

Inputs are then z-scored with training means and SDs. There is no feature selection, so it cannot leak.

## 4. Evaluation without selection leakage

![Nested evaluation](figures/nested_evaluation.png)

**Outer loop.** 5 stratified folds, repeated with 5 new seeds (101 to 105). Each patient is tested once per repeat. Each fold has 848 test and 3,392 training patients.

**Inner loop.** 5 stratified folds within the 3,392 outer-training patients.

| Step | Data used | Frozen in |
|---|---|---|
| 1. Fit imputation, scaling, graph and SMOTE | 4 inner folds, refitted every time | |
| 2. Score each candidate setting (mean AUROC) | the remaining inner fold | |
| 3. Choose settings; take the median early-stopping epoch | inner results | `selection.json` |
| 4. Fit calibration (Platt) and three thresholds | inner out-of-fold predictions of the chosen setting | `selection.json` |
| 5. **Freeze:** hash every selection of every model | | `selections.json` |
| 6. Refit on all outer-training patients | 3,392 patients | |
| 7. Score the outer test fold once | 848 patients | `predictions.csv` |

**How this is enforced**
- The tuning function receives only outer-training rows. It has no access to test rows.
- Test scoring refuses to run without a protocol lock that matches the configuration and code exactly.
- It also refuses if any model's selection is missing or has changed since step 5.
- The pilot runs steps 1 to 4 only, so test predictions do not exist.

The scalar gate is named as the proposed model in advance. If another method scores better, that is an exploratory finding.

**A small remaining optimism:** early stopping and the inner score use the same inner fold, so *inner* scores are slightly optimistic. Outer results are not affected.

## 5. Statistical method

### 5.1 Estimate

AUROC and AUPRC are computed inside each test fold, because scores from separately trained models are not directly comparable. They are averaged over folds, then over repeats. The spread between repeats is reported separately.

### 5.2 Nadeau-Bengio correction: assumptions

With J = 25 fold differences, mean *d* and variance *s²*, the interval is

*d* ± *t*(J − 1) × √[(1/J + n_test/n_train) × *s²*], where n_test/n_train = 1/4.

The usual formula has only 1/J. The extra term allows for training sets that share patients.

| Assumption | Does it hold here? |
|---|---|
| Any two fold results have the same correlation, equal to the test share (0.2) | **Approximate.** Folds in one repeat have disjoint test sets; folds in different repeats share some test patients |
| Derived for repeated random splits | Repeated k-fold cross-validation is a later, widely used extension |
| The score is an average of per-patient losses | **Not exactly.** AUROC averages over pairs of patients. With about 129 cases and 719 controls per fold, it behaves approximately like a patient average |
| Fold differences are roughly normal | Plausible at this fold size; will be checked |
| 24 degrees of freedom | Convention, not exact |

No unbiased estimator exists for the variance of k-fold cross-validation, so any such interval is an approximation. That is why I tested it by simulation.

### 5.3 Paired patient bootstrap

Each draw resamples the 4,240 patients. A chosen patient brings **all five** of their out-of-fold predictions, for **both** models. Every fold score is then recalculated. Repeated predictions are therefore never treated as independent, and comparisons stay paired. A test confirms that copying a repeat five times does not narrow the interval.

Resampling duplicates patients, which inflates AUPRC in every draw. Intervals are therefore centred on the estimate.

### 5.4 Investigation of the 91% coverage

Repeated with 1,200 artificial cohorts of 4,240 patients. Values are the share of "95%" intervals that contain the true value.

| Interval | One model (4 cases) | Difference: models that differ | Difference: truly equal models |
|---|---|---|---|
| 25 folds as independent | 53–60% | 66% | 54% |
| Plain patient bootstrap | 90–94% | 92% | **85%** |
| Bootstrap of each patient's averaged prediction | 90–94% | 85% | 88% |
| **Patient bootstrap + variance between repeats** | 93–95% | 96% | 92% |
| **Nadeau-Bengio** | 94–97% | 96% | 95% |

*600 cohorts per column; simulation error is about ±1 point near 95% and ±1.5 points near 85%. Full table: `interval_coverage.csv`.*

**Findings**
- The plain bootstrap must not be called a reliable 95% interval. With truly equal models it would declare a false difference about 15% of the time instead of 5%.
- **Cause:** it keeps every prediction fixed. In cross-validation, each patient also helps to train the models that score other patients. The bootstrap misses that variation, so its intervals are too narrow.
- Restricting the claim to "the fitted models" does not repair it: coverage for that target was 87–94%. An earlier draft suggested it would.
- Averaging a patient's five predictions first does not help. It also changes the question, because it evaluates an ensemble of five models.
- Adding the variance between repeats restores coverage to 92–96%. This adjustment is practical, not derived from theory, and this table covers AUROC only. A later check of all metrics is in `GATE2_VERIFICATION_REPORT.md`.
- Nadeau-Bengio was the most reliable for comparisons, at 95–96%.

### 5.5 Reporting rules

- **One model, all metrics:** patient bootstrap with the variance between repeats added, called the *adjusted patient bootstrap*. It is a **heuristic**. Its stated target is the **models and thresholds actually fitted in this cohort**. It must not be presented as covering models refitted in new cohorts, above all for specificity at 80% sensitivity and for the Youden metrics.
- **Calibration intercept:** calculated with the slope held at 1 (calibration in the large).
- **Comparisons:** Nadeau-Bengio is the main interval, with the adjusted paired bootstrap beside it. A difference is called *supported* only if the adjusted p-value is below 0.05 **and** the adjusted bootstrap interval of the paired difference excludes 0 on the same side. Otherwise it is *not established*.
- **Multiplicity:** the primary comparison uses 95%. The three secondary comparisons use 98.3% intervals (Bonferroni) and Holm-adjusted p-values. Exploratory intervals are unadjusted.
- **Emphasis:** estimate and interval first. P-values are supporting information.
- **The 0.02 benchmark** was set in advance to describe the size of an AUROC difference. It is **not** a clinical threshold, and passing it will not be called clinically meaningful.

### 5.6 Limitations

- The adjusted bootstrap covers the fitted models 92–100% of the time, but models refitted in new cohorts only 57–100%, depending on the metric (`threshold_interval_coverage.csv`). The fitted-model target was adopted after seeing these simulation results, before any cohort results.
- AUPRC is about 0.01 too high on average at this fold size.
- The simulation used logistic regression and gradient boosting, not graph networks, which would take many hours. Coverage for networks is assumed to be similar, not shown.
- Differences below about 0.02 may not be detectable with 644 events.
- This is internal validation on one cohort.

## 6. Graph specification

![Graph inference](figures/graph_inference.png)

| Item | Decision | Reason |
|---|---|---|
| Nodes | training patients; held-out patients join only to be scored | inductive use on new patients |
| Distance A (default) | Gower-type: continuous variables scaled by the training 5th to 95th percentile range and clipped to 0–1; education scaled 0–1; binary variables count 0 or 1; mean absolute difference | each predictor has a bounded, comparable influence |
| Distance B | Euclidean on z-scores | common choice, kept as a candidate |
| k | 5, 10 or 20 | local to moderately smooth |
| Direction | each patient receives from their own k nearest training patients | the same rule applies to training and held-out patients |
| Edge weights | none preset; attention learns them | avoids an extra kernel setting |
| Self-loop | yes | a patient keeps their own information |
| Normalisation | attention weights sum to 1 over neighbours and self | no degree normalisation needed |
| Encoder | 2 GAT layers, 4 heads, 32 units | reaches neighbours of neighbours |

- **Choosing the graph:** the 6 combinations of distance and k are compared by inner validation using the graph-only model. The chosen graph is then shared by every fusion method in that fold, so only the fusion rule differs.
- **Inference:** a held-out patient finds k training patients using training-fitted scaling. The first layer reads those patients' inputs, and the second reads their first-layer embeddings. Training embeddings do not change.
- **Labels** are never used to build edges. They enter only through the training loss.
- **Effect of distance A:** with k = 15, the share of a stroke patient's neighbours who also had a stroke falls from 100% to 12%. This check used features only, not outcomes.

## 7. Models

![Architecture](figures/architecture.png)

| Group | Model | Purpose |
|---|---|---|
| Baselines | logistic regression, random forest, gradient boosting, MLP | reference |
| Graph | graph-only GAT | graph baseline |
| Fusion | fixed (1, 1) | no learned weighting |
| | two global trainable scalars | rule described in the original work |
| | concatenation | standard alternative |
| | **scalar gate**: one weight per patient | proposed |
| | feature-wise gate: one weight per hidden unit | does finer gating help? |
| Controls | scalar gate with random neighbours | Q2 |
| | scalar gate with no neighbours | same parameters, no graph information |
| Supplement | Bi-LSTM on 1 or 5 copies of the record | original feature branch |

All fusion models share the same encoders and linear classifier. With a linear classifier, fixed and global-scalar fusion are special cases of concatenation, so global scalars alone are a weak claim to novelty.

Parameter counts, fit time and prediction time are reported for every model.

**Tuning candidates per model:** logistic regression 5, random forest 3, gradient boosting 6, graph 6, every other network 4 (dropout and weight decay).

## 8. Class imbalance

Class-weighted loss is used for all main models. Two alternatives, no weighting and SMOTENC on training rows only, are tested on logistic regression and the MLP. They answer one question: does rebalancing improve ranking, or only move the threshold? Synthetic patients never enter the graph.

## 9. Metrics

| Metric | Why, at 15.2% prevalence |
|---|---|
| **AUROC** (primary) | ranking quality, independent of threshold and prevalence |
| AUPRC | focuses on the minority class; chance level is 0.152 |
| Brier score | accuracy of predicted risk; predicting 15.2% for everyone scores 0.129 |
| Calibration curve, slope, intercept | whether a predicted 20% risk means 20% |
| Sensitivity (recall), specificity | share of cases found; share of non-cases cleared |
| PPV (precision), NPV | reliability of a positive or negative flag at this prevalence |
| F1, confusion matrix | combined summary; actual numbers of errors |

**Operating points.** Every threshold comes from inner out-of-fold predictions and is then applied unchanged to the test fold.

| Operating point | Threshold rule | Main result |
|---|---|---|
| 80% specificity | highest sensitivity with inner specificity of at least 80% | sensitivity |
| 80% sensitivity | highest threshold with inner sensitivity of at least 80% | specificity |
| Youden's J (exploratory) | maximises sensitivity + specificity | both |

The achieved test specificity or sensitivity will be close to 80%, not exactly 80%. Forcing exactly 80% would mean choosing the threshold on test data. Both achieved values are always reported. No operating point is claimed to be the best clinically.

Accuracy appears only in supplementary files, because predicting "no CHD" for everyone scores 84.8%.

## 10. Experiment matrix

Times come from version 2 code on a full-size **artificial** cohort (Intel Xeon 2.1 GHz, 4 cores).

| ID | Experiment | Question | Models | Core-seconds per outer fold |
|---|---|---|---|---|
| E1 | Baselines | reference, Q4 | 4 | 70 |
| E2 | Graph-only, choice of graph | does the graph work alone? | 1 | 290 |
| E3 | Fusion rules | Q1, Q3 | 5 | 1,100 |
| E4 | Random and no neighbours | Q2 | 2 | 250 |
| E5 | Imbalance | weighting vs alternatives | 4 | 35 |
| E6 | Iterative imputation (logistic regression, scalar gate) | do conclusions depend on imputation? | 2 | 220 |
| E7 | Bi-LSTM on static copies | supplement, exploratory | 2 | 60 |
| E8 | Robustness, no retraining | stability under worse data | reuses E1, E3 | small |
| | Final refits | | | 100 |
| | **Total** | | **20** | **about 2,100** |

- **Full experiment:** 20 models × 25 folds = 500 evaluations, **roughly 3.5 to 4 hours on 4 cores**. The Gate 1 estimate of 2.5 hours was too low.
- **Pilot (Gate 3):** 6 models on 2 outer folds, **about 10 minutes**, validation results only.
- **E8:** adds noise of 0.1 and 0.25 SD to continuous predictors, removes 10%, 20% and 30% of test values at random, and scores patients with complete records separately.

## 11. Leakage, reproducibility and testing checklists

See `GATE2_TEST_REPORT.md`, which lists each safeguard with the automated test that checks it.

## 12. Bi-LSTM

The Bi-LSTM is a supplementary, exploratory comparison. **Copies of one static record are not a temporal sequence.** It cannot support any claim about learning disease progression. With one copy, its recurrent and attention weights have no effect, which the tests confirm.

## 13. What the paper may claim

- **Cross-sectional data:** each patient was measured once. The Bi-LSTM is an architectural comparison on a static record. It is not part of the central claim.
- **Association, not cause:** SHAP values and attention weights describe the model, not clinical causes.
- **Graph benefit:** claimed only if Q1 **and** Q2 are both supported.
- **Generalisation:** no claim beyond this cohort without external validation.

## 14. Decisions taken at Gate 1

| # | Decision |
|---|---|
| D1 | 0.02 AUROC is a benchmark for interpretation only |
| D2 | Fixed-specificity and fixed-sensitivity operating points; Youden exploratory; all thresholds from inner folds |
| D3 | Scalar gate vs MLP is primary; three secondary comparisons, adjusted |
| D4 | Bi-LSTM is supplementary and exploratory |
| D5 | Nested cross-validation, with selections frozen before testing |
| D6 | The pilot shows validation results only; test folds are locked |
| D7 | Version 1 runs are archived, labelled superseded and excluded |
