# Dataset integrity report

**Result:** the file matches the intended cohort and passes every integrity check. **Two provenance questions need an answer from the authors before publication.** No model was used.

## 1. Provenance

| Question | Answer | Certainty |
|---|---|---|
| Immediate source | the Kaggle page `aasheesh200/framingham-heart-study-dataset`, as cited by the authors | stated by the authors; the file itself carries no source information |
| Version | not recorded | the file is identified by its hash instead |
| Licence | the Kaggle page lists **"Unknown"** | read from search results; the page could not be opened here |
| Underlying study | Framingham Heart Study. The variables resemble the public *teaching* dataset distributed by BioLINCC (NHLBI) | likely, not proven |

**Needs a decision before publication**

1. **Suitability.** The teaching dataset's documentation reportedly calls it *inappropriate for publication purposes*, because it was altered to protect confidentiality. If this file comes from it, the authors should ask BioLINCC, or request the research version of the data. The original document could not be opened from this environment, so please read it directly.
2. **Licence.** "Unknown" gives no clear permission to use or redistribute the data.

These questions do not affect the engineering pilot. They do affect whether results from this file can be published.

## 2. Identity

| Property | Value |
|---|---|
| SHA-256 | `2c0e57dc0361b420becf1facec0a054af06c420eae0ae2faf0fdc8591fadb018` |
| Size | 191,803 bytes, plain ASCII, old Mac (CR) line endings, read correctly |
| Patients | 4,240, one row each |
| Columns | 16: 15 predictors and `TenYearCHD` |
| Matches the frozen configuration (rows, events, missing counts, means) | yes |
| Storage | read-only, outside the repository, unchanged by the pilot |

## 3. Target

`TenYearCHD`: 1 = coronary heart disease within ten years, 0 = not. No value is missing.

| CHD | No CHD | Event rate |
|---|---|---|
| 644 | 3,596 | 15.2% |

## 4. Predictors

Meanings follow the usual public description. The file has no data dictionary.

| Column | Meaning | Type | Min | Median | Max | Missing | Distinct values |
|---|---|---|---|---|---|---|---|
| `age` | age (years) | continuous | 32 | 49 | 70 | 0 | 39 |
| `cigsPerDay` | cigarettes per day | continuous | 0 | 0 | 70 | 29 | 33 |
| `totChol` | total cholesterol (mg/dL) | continuous | 107 | 234 | 696 | 50 | 248 |
| `sysBP` | systolic pressure (mmHg) | continuous | 83.5 | 128 | 295 | 0 | 234 |
| `diaBP` | diastolic pressure (mmHg) | continuous | 48 | 82 | 142.5 | 0 | 146 |
| `BMI` | body mass index (kg/m²) | continuous | 15.54 | 25.4 | 56.8 | 19 | 1364 |
| `heartRate` | heart rate (per minute) | continuous | 44 | 75 | 143 | 1 | 73 |
| `glucose` | glucose (mg/dL) | continuous | 40 | 78 | 394 | 388 | 143 |
| `education` | education level, 1 to 4 | ordinal | 1 | 2 | 4 | 105 | 4 |
| `male` | male sex | binary | 0 | 0 | 1 | 0 | 2 |
| `currentSmoker` | current smoker | binary | 0 | 0 | 1 | 0 | 2 |
| `BPMeds` | on blood pressure medication | binary | 0 | 0 | 1 | 53 | 2 |
| `prevalentStroke` | previous stroke | binary | 0 | 0 | 1 | 0 | 2 |
| `prevalentHyp` | hypertension | binary | 0 | 0 | 1 | 0 | 2 |
| `diabetes` | diabetes | binary | 0 | 0 | 1 | 0 | 2 |

Number of patients with value 1: male 1,820, currentSmoker 2,095, BPMeds 124, prevalentStroke 25, prevalentHyp 1,317, diabetes 109.
Education levels 1 to 4: 1,720, 1,253, 689, 473.

## 5. Missing values per patient

| Missing values | Patients |
|---|---|
| 0 | 3,658 |
| 1 | 521 |
| 2 | 59 |
| 3 | 2 |

## 6. Checks

| Check | Result |
|---|---|
| Duplicate rows, with or without the target | 0 and 0 |
| Patient identifiers | none; no column has more than half its values distinct |
| Order of rows related to the outcome | no (correlation -0.009) |
| Systolic not above diastolic | 0 |
| Non-smoker with cigarettes | 0 |
| Smoker with zero cigarettes | 0 |
| Missing cigarettes in non-smokers | 0 |
| Medication without hypertension | 0 |
| Glucose of 200 or more without diabetes | 0 |
| Values outside plausible limits | 1: one cholesterol value of 696 mg/dL |

The cholesterol value is extreme but possible. It is kept, as the frozen design has no exclusion rule.

## 7. Target leakage

- Every predictor describes the baseline examination. None is recorded after the outcome, according to the public description.
- No single predictor nearly reproduces the outcome. The strongest is age, with a separation of 0.68 (0.5 = none, 1 = complete).
- **Observation:** 10 of the 19 patients without a BMI value had CHD, against 15% overall. Missing BMI is therefore related to the outcome. This is not information from the future, and the models get no flag for imputed values. A flexible model could still partly recognise the filled-in value, though with 19 patients the effect should be small. It should be mentioned as a limitation.

## 8. Limits of this file

- One record per patient, so there is **no longitudinal information**.
- No follow-up times, and no field showing whether CHD was already present at baseline.
