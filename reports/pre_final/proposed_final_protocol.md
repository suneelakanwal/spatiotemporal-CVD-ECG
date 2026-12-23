# Proposed final protocol

**Status: proposal, on hold. Not frozen.** It cannot be frozen until a dataset and an outcome are approved. No lock file exists.

## 1. What must be decided first

| # | Decision | Recommendation |
|---|---|---|
| P1 | Dataset | not the current file; request FHS-Cohort (see the provenance report) |
| P2 | Outcome | replace `TenYearCHD`, see section 2 |
| P3 | Whether real repeated examinations are used | decide after seeing what the approved data contain, before any modelling |

## 2. Outcome: required change

This applies to **any** Framingham source.

| Element | Proposal |
|---|---|
| Population | no CHD at baseline |
| Event | first CHD event within ten years, using the event indicator **and** its date |
| Non-event | no CHD within ten years, **including** people who died of another cause |
| Lost to follow-up before ten years | outcome unknown: weight by the probability of remaining under observation; excluding them is a sensitivity analysis |
| Sensitivity analysis | death from other causes treated as a competing event |

**Why this cannot be handled silently:** it changes the scientific question, the event rate and the statistical power. In the current file it would leave 379 events instead of 644, about 76 per test fold instead of 129.

## 3. What stays as approved

These parts do not depend on the dataset.

| Part | Rule |
|---|---|
| Evaluation | 5 outer folds × 5 repeats, 5 inner folds; all selection frozen before any test fold is scored |
| Primary comparison | scalar gate vs MLP, AUROC |
| Secondary comparisons | scalar gate vs random neighbours, fixed fusion, logistic regression; Holm correction |
| Decision rule | adjusted p below 0.05 **and** paired bootstrap interval excludes 0 on the same side |
| Intervals | Nadeau-Bengio for comparisons; adjusted bootstrap for single models, described as covering the models fitted in this cohort only |
| Models and search ranges | the 20 models in `configs/framingham.yaml`, unchanged. Settings selected at Gate 3 do not alter them |
| Preprocessing | fitted on training rows only |
| 0.02 AUROC | descriptive benchmark, never called clinically meaningful |
| Bi-LSTM on copied records | exploratory supplement; not a temporal model |

## 4. What must be repeated for a new dataset or outcome

1. Data integrity, split and preprocessing audits.
2. Interval coverage simulation at the new event rate and sample size.
3. A statement of the smallest AUROC difference the study can detect.
4. Updated configuration, tests and predictor list.
5. A short validation-only pilot.

## 5. Steps to the final run

| Step | Condition |
|---|---|
| 1. Approve dataset and outcome | written permission or clear licence on file |
| 2. Repeat section 4 | all checks pass |
| 3. Review the updated protocol | author approval |
| 4. Create `experiment/framingham-final` from the approved commit | lockfile environment, all tests pass |
| 5. Freeze (`scripts/freeze_protocol.py`) | records configuration, code hash, commit and approval |
| 6. Run once; score test folds once | no change after freezing |
| 7. Report all planned comparisons, whatever the result | |

**Stop rule:** if a fault appears after freezing, stop, document it, and seek approval before any change.

## 6. If the authors decide to keep the current file

This is not recommended. It would need written agreement from BioLINCC, the corrected outcome, the repeats in section 4, and a clear statement in the paper that the data are an altered teaching version.
