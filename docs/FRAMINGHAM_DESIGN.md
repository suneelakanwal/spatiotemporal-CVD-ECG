# Framingham experiment: revised design (version 2)

**Gate 1, for review.** Version 1 is in the git history. The code in `cvd/` still implements version 1 and will be updated at Gate 2, after approval.

No result from the cohort has been examined. A version 1 run was stopped at 105 of 425 runs. Its scores were never opened, and nothing here is based on them.

## 1. Research questions

| # | Question | Answered by |
|---|---|---|
| Q1 | Does the patient graph improve on the patient's own features? | scalar gate vs MLP |
| Q2 | If so, is it because the neighbours are *similar*? | scalar gate vs the same model with random neighbours |
| Q3 | Does a learned gate improve on fixed weights? | scalar gate vs fixed (1, 1) |
| Q4 | Is the added complexity worthwhile? | scalar gate vs logistic regression |

These four are the confirmatory comparisons. All others are exploratory and will be labelled that way.

**A prior expectation to state in the paper:** the graph is computed from the same 15 predictors the MLP already sees. It adds no new measurement about a patient. It can only help by smoothing over similar patients, so no gain is a realistic outcome.

## 2. Changes from version 1

| Finding | Evidence | Change |
|---|---|---|
| Euclidean distance on z-scores lets rare binary variables dominate the graph | A prior stroke is worth 13 standard deviations. For all 25 stroke patients, **all 15 nearest neighbours were also stroke patients** | A mixed-type distance becomes the default; z-score Euclidean remains a candidate |
| One validation split of 679 patients (103 events) is a noisy basis for tuning | small sample | Nested cross-validation |
| The patient bootstrap is slightly too narrow for comparing models | simulation, section 5 | Corrected interval for comparisons |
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

**Outer loop.** Patients are shuffled and divided into 5 folds with equal event rates. This is repeated with 5 seeds. Each patient is tested once per repeat, five times in total. Each fold has 848 test and 3,392 training patients.

**Inner loop.** The 3,392 outer-training patients are divided into 5 inner folds. Within them:

1. every candidate setting is scored by mean inner-validation AUROC, with preprocessing refitted in each inner fold;
2. the best setting is chosen, and networks take the median early-stopping epoch;
3. calibration and threshold are fitted on that setting's out-of-fold predictions;
4. the model is refitted on all 3,392 patients;
5. the 848 test patients are scored once.

**Fusion methods are compared, not selected.** The scalar gate is named as the proposed model now. If another method scores better, it is reported as exploratory.

**Cost.** Nested tuning needs about 11,400 model fits instead of about 1,800, or roughly 2.5 hours instead of about 25 minutes on 4 CPU cores.

## 5. Statistical method

**Estimate.** AUROC and AUPRC are computed inside each test fold, because scores from separately trained models are not directly comparable. The 5 folds are averaged within a repeat, then the 5 repeats are averaged. The spread between repeats is reported separately, as sensitivity to the split.

**Dependence.** The same patients recur in every repeat, and training sets overlap. The 25 values are not independent experiments. I compared three interval methods on 300 artificial cohorts of this size, with known true values:

| "95%" interval | Logistic AUROC | Boosting AUROC | Difference between them |
|---|---|---|---|
| 25 folds treated as independent | 59% | 54% | 63% |
| Patient bootstrap | **95%** | **93%** | 91% |
| Nadeau-Bengio correction | 97% | 95% | **95%** |

*Share of intervals containing the true value; it should be 95%. Simulation error is about ±1.3 points near 95% and about ±3 points for the first row. Reproduce with `scripts/check_interval_coverage.py`.*

**Method chosen**

- **One model's metrics:** patient bootstrap with 2,000 draws. A drawn patient brings all five of their predictions, and the whole estimate is recalculated.
- **Paired comparisons:** the difference on identical folds, with the Nadeau-Bengio corrected interval, which widens the variance for overlapping training sets. The paired patient bootstrap is reported beside it.
- **Multiplicity:** the four confirmatory comparisons use 98.75% intervals (Bonferroni).
- **Claims:** "better" requires the corrected interval to exclude 0. "Practically equivalent" requires it to lie within ±0.02 AUROC. Otherwise the result is *inconclusive*.

**Limitations**
- The bootstrap holds the fitted models fixed, so it misses variation from retraining. This explains the 91%.
- The Nadeau-Bengio correction is an approximation. It was checked here on two model types, not on graph networks.
- In the simulation, comparisons had a margin of about ±0.014 at 95%, and would be wider at 98.75%. **Gains below about 0.02 AUROC probably cannot be demonstrated with this cohort.**
- All results are internal validation on one cohort.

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
| Sensitivity (recall) | share of future CHD cases found |
| Specificity | share of non-cases correctly cleared |
| Precision | share of flagged patients who develop CHD |
| F1 | balance of precision and recall; depends on prevalence |
| Confusion matrix | actual numbers of errors |
| Brier score | accuracy of the predicted risk; predicting 15.2% for everyone scores 0.129 |
| Calibration curve, slope, intercept | whether a predicted 20% risk means 20% |

Accuracy appears only in supplementary tables, because predicting "no CHD" for everyone scores 84.8%. Threshold metrics use the inner-loop threshold and are computed per repeat over the whole cohort, then averaged, with patient-bootstrap intervals.

## 10. Experiment matrix

Estimated from fit times measured on artificial data (Intel Xeon 2.1 GHz, 4 cores).

| ID | Experiment | Question | Models | Core-seconds per outer fold |
|---|---|---|---|---|
| E1 | Baselines | reference, Q4 | 4 | 60 |
| E2 | Graph-only, choice of graph | does the graph work alone? | 1 | 215 |
| E3 | Fusion rules | Q1, Q3 | 5 | 725 |
| E4 | Random and no neighbours | Q2 | 2 | 175 |
| E5 | Imbalance | weighting vs alternatives | 4 | 15 |
| E6 | Iterative imputation (logistic regression, scalar gate) | do conclusions depend on imputation? | 2 | 145 |
| E7 | Bi-LSTM on static copies | original branch, supplement | 2 | 60 |
| E8 | Robustness, no retraining | stability under worse data | reuses E1, E3 | under 5 |
| | **Total** | | **20** | **about 1,400** |

- **Full experiment:** 20 models × 25 folds = 500 evaluations, about 35,000 core-seconds, or **roughly 2.5 hours on 4 cores**. The pilot will replace this estimate.
- **E8:** adds noise of 0.1 and 0.25 SD to continuous predictors, removes 10%, 20% and 30% of test values at random, and scores patients with complete records separately.
- **Pilot (Gate 3):** 6 models (logistic regression, gradient boosting, MLP, graph-only, fixed fusion, scalar gate) on 2 outer folds, about 5 minutes. **It reports inner-validation results only.** Test scores stay unopened, because changing the design after seeing them would leak.

## 11. Leakage-prevention checklist

"Tested" means an automated test exists for version 1. All of them must pass again on version 2.

| Safeguard | Status |
|---|---|
| Outer partitions never overlap; each patient tested once per repeat | tested |
| Altered test features and swapped test labels leave tuning and threshold unchanged | tested |
| Graph neighbours are training patients only, including with duplicate patients | tested |
| A held-out prediction is unaffected by other held-out patients | tested |
| SMOTE changes training rows only, with valid categories | tested |
| Random labels give AUROC near 0.5 | tested |
| Wrong file, missing labels or wrong columns stop the run | tested |
| Preprocessing refitted in every inner fold | Gate 2 |
| Distance scaling fitted on training patients only | Gate 2 |
| Calibration, threshold and epoch from inner predictions only | Gate 2 |
| Permuting neighbours changes the prediction (graph reaches the classifier) | Gate 2 |
| Pilot cannot display test scores | Gate 2 |

## 12. Reproducibility and testing checklist

| Item | Status |
|---|---|
| Original `src/` unchanged | done |
| Same seed gives identical predictions | tested |
| Interrupted runs resume; mixed configurations or data are refused | tested |
| Saved per run: configuration and data hashes, seed, split, predictions, checkpoint, preprocessing, history, package versions | done |
| Hardware and code version saved per run | Gate 2 |
| Forward pass, output shape and non-zero gradients in every parameter group, for every model | Gate 2 |
| Each network can overfit a small sample | Gate 2 |
| Recovery of a planted graph effect on synthetic data, and no gain when none is planted | Gate 2 |
| Full nested pipeline on synthetic data | Gate 2 |
| Tables and figures built from saved predictions only | tables done, figures Gate 2 |

## 13. What the paper may claim

- **Cross-sectional data:** each patient was measured once. The Bi-LSTM is an architectural comparison on a static record. It does not learn disease progression and is not part of the central claim.
- **Association, not cause:** SHAP values and attention weights describe the model, not clinical causes.
- **Graph benefit:** claimed only if Q1 **and** Q2 are both supported.
- **Generalisation:** no claim beyond this cohort without external validation.

## 14. Decisions needed

| # | Decision | Recommendation |
|---|---|---|
| D1 | Smallest AUROC difference that matters | 0.02, close to what this cohort can resolve |
| D2 | Decision threshold | maximise sensitivity + specificity; the alternative is to fix sensitivity at 80%, which suits screening |
| D3 | The four confirmatory comparisons (section 1) | accept |
| D4 | Meaning of "original feature-only architecture" | the Bi-LSTM on a repeated record, in the supplement only |
| D5 | Nested cross-validation at about 2.5 hours | accept |
| D6 | Pilot shows inner-validation results only | accept |
| D7 | The 105 unopened version 1 runs | delete them; the final run uses new seeds either way |
