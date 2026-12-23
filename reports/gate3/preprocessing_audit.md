# Preprocessing and leakage audit

**Result:** every check passes on the real data in all 10 pilot partitions (2 outer × 5 inner folds). This audit fitted no model.

| Requirement | How it was checked | Result |
|---|---|---|
| Target not among the inputs | exactly 15 named inputs, target absent | pass |
| Imputation fitted on fitting rows only | fill values equal those calculated by separate code from those rows | pass |
| Scaling fitted on fitting rows only | means and SDs equal separate calculations | pass |
| Encoding | none is fitted: binary columns stay 0/1 and education stays 1 to 4, then all are scaled | not applicable |
| Held-out rows have no influence | their values were replaced with nonsense; fitting data and graph stayed identical | pass |
| Outcomes have no influence on inputs or graph | outcomes were reversed; fitting data and graph stayed identical | pass |
| Graph uses fitting patients as neighbours | every neighbour index checked, both distance measures | pass |
| Graph is correct | distances equal a brute-force search, k = 20 | pass |
| No patient is their own neighbour | checked for every patient | pass |
| No preprocessing before the split | all 15 scaling means differ from whole-cohort means in every partition | pass |
| SMOTE inside fitting rows only | none of the six pilot models uses it; the function was checked separately and keeps real rows and valid categories | pass |
| Patient identifiers | none in the file; row numbers are never passed to a model | pass |
| No artificial time sequences | no pilot model has a sequence input; no code joins rows of different patients | pass |

**Second check, during model fitting.** The pilot was repeated with an observer that stops if any fit uses the wrong patients. It confirmed 290 preprocessing fits and 290 model fits. When a leak was planted on purpose, the observer stopped the run.

**For the later full experiment:** the approved supplement contains a Bi-LSTM that reads *copies of the same patient's record*. It is labelled exploratory and is not a temporal sequence. It was not run here.
