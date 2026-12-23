# Corrected outcome: what changed

> **Draft, paused.** Work stopped here when the master plan began. Known open point: 16 patients of unknown status are still counted as negative.

Branch `outcome/framingham-corrected-label`, started from `2e09d2e`. **No model was trained on the cohort, no performance result exists, and the manuscript was not changed.** All earlier branches and reports are intact.

## 1. Dataset preserved

| Item | Value |
|---|---|
| Source | https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset/data, version 1; publicly accessible page; downloaded by the authors |
| SHA-256 | `2c0e57dc0361b420becf1facec0a054af06c420eae0ae2faf0fdc8591fadb018`, the same before and after this work |
| Size | 191,803 bytes; 4,240 rows × 16 columns; no duplicate rows |
| Missing | 582 rows with at least one missing value |

| Column | Type | Missing |
|---|---|---|
| glucose | decimal | 388 (9.15%) |
| education | decimal | 105 (2.48%) |
| BPMeds | decimal | 53 (1.25%) |
| totChol | decimal | 50 (1.18%) |
| cigsPerDay | decimal | 29 (0.68%) |
| BMI | decimal | 19 (0.45%) |
| heartRate | decimal | 1 (0.02%) |
| sysBP, diaBP | decimal | 0 |
| male, age, currentSmoker, prevalentStroke, prevalentHyp, diabetes, TenYearCHD | integer | 0 |

## 2. Outcome corrected

A private file holds every original line unchanged, plus `CHD10_corrected` and `CHD10_status`. `TenYearCHD` stays beside them.

| | Patients |
|---|---|
| Original positives | 644 |
| Corrected positives | 379 |
| Disagreements | 265: 249 died without CHD, 16 whose CHD follow-up ended early |
| CHD cases missed by the original label | 0 |

Participant-level proof: `linkage_report.md`.

## 3. Code

| File | Change |
|---|---|
| `cvd/data/outcome.py` | new: eligibility, outcome, reasons, one-to-one link, label checks |
| `scripts/build_corrected_outcome.py` | new: builds the private file; accepts only the approved CSV; never overwrites |
| `scripts/verify_row_linkage.py` | new: row-level proof |
| `scripts/check_corrected_cohort.py`, `check_power.py` | new: fold counts and power |
| `configs/framingham_corrected.yaml` | new: only the `dataset` section differs from the old file, which is kept |
| `cvd/data/framingham.py` | checks the file hash and both labels; refuses anything known after baseline as a predictor |
| `cvd/protocol.py` | the original label can no longer be frozen or tested |
| `cvd/evaluation/framingham.py`, `cvd/training/framingham.py` | two sensitivity analyses; event rate and no-skill values in the report |
| `scripts/run_framingham.py`, `freeze_protocol.py` | use the new configuration by default |
| `notebooks/02_framingham_corrected.ipynb` | new Colab notebook; the old one is kept. **Not run on Colab** |

Models, graph construction, preprocessing, folds and comparisons are unchanged.

## 4. Tests

| Check | Result |
|---|---|
| Full test suite, locked environment | 165 of 165 passed; one test added afterwards (row linkage) passed alone. The full suite of 166 has not been rerun |
| Planted bugs detected | **19 of 19**, including the original labelling fault |
| Original label and status changed, predictors unchanged | selections and predictions identical: no leakage |
| Original CSV given to the new pipeline | refused |
| Final stage without a lock | refused; nothing written |

## 5. Unresolved

| Issue | Status |
|---|---|
| Publication and licence | Kaggle lists the licence as "Unknown". Public availability there does not grant publication rights. BioLINCC calls the underlying teaching data unsuitable for publication. **No permission has been obtained** |
| D1: add the original paper's network as two exploratory models? | authors to decide |
| Lower power | 80% power needs a true AUROC difference of about 0.026 |
| `ANYCHD` | not compared with a file obtained directly from BioLINCC |
| Building the private file | needs a public copy of the event data; the CSV alone is not enough |

## 6. Next step for approval

Approve `protocol.md` and decide D1. Then a validation-only pilot on the corrected outcome, with the same scope as Gate 3. Test folds stay locked.
