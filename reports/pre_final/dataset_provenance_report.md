# Dataset provenance and publication suitability

> **Updated by the [outcome-label audit](../label_audit/outcome_label_audit.md).** It corrects one description below (the 16 patients) and adds a published precedent for approved use of these data.

**Conclusions**

1. **The source is established.** The cohort file is derived from the BioLINCC Framingham **teaching** dataset. All 4,240 patients match it on all 15 predictors, in the same order.
2. **It is not suitable for publication.** BioLINCC states this explicitly.
3. **The outcome column is wrong.** `TenYearCHD = 1` does not mean CHD within ten years. Of the 644 patients labelled 1, **265 (41%) had no CHD in the follow-up**.

**Recommendation:** do not run the full experiment on this file. Conclusion 3 would apply even if permission were granted.

No model was trained for this report.

## 1. The chain of sources

| Step | Evidence | Status |
|---|---|---|
| Our file = Kaggle `aasheesh200/framingham-heart-study-dataset`, version 1, 19 April 2022 | identical SHA-256 `2c0e57dc…b018`; download confirmed by the authors | proven |
| A Hugging Face mirror of that page holds the same file | identical SHA-256 | proven |
| Kaggle file = BioLINCC teaching data, first examination, without patients who already had CHD | 4,434 participants − 194 = 4,240; every predictor value and every missing value equal; same order | proven |
| Who converted it, and how the outcome was made | the Kaggle page names no source | unknown; the rule is reconstructed in section 3 |

**How the teaching data were obtained.** The CRAN package `riskCommunicator` 1.0.1 redistributes all 11,627 rows. It is a second-hand copy, so it was checked against BioLINCC's official documentation: all 16 published counts compared were equal, as were the published ranges.

**The Hosmer-Lemeshow textbook data were not examined.** The exact match above makes that origin unnecessary to explain this file.

To repeat the comparison: `scripts/check_provenance.py`. Counts: `provenance_check.json`.

## 2. May it be used in a publication?

| Source | Statement |
|---|---|
| BioLINCC documentation (2021a) | "specific methods were employed to ensure an anonymous dataset that protects patient confidentiality; therefore, **this dataset is inappropriate for publication purposes**" |
| BioLINCC teaching page | "teaching datasets are **completely unsuitable for publication purposes** since specific statistical measures were used to create anonymous versions" |
| Kaggle page | licence "Unknown"; no source, citation or terms |
| `riskCommunicator` | GPL-3 for the package; this does not change BioLINCC's statement about the data |

- The warning concerns **scientific validity** as well as permission: values may have been altered.
- Use by other papers does not establish permission.
- BioLINCC provides the teaching data on request. We obtained ours from Kaggle, not from BioLINCC.

A draft enquiry is in `enquiry_to_biolincc.md`. It has **not** been sent.

## 3. The outcome column is wrong

In the teaching data, `ANYCHD` records whether CHD occurred. `TIMECHD` records the day of the first CHD event **or, if there was none, the day follow-up ended**.

The rule "`TIMECHD` is at most 3,650 days", ignoring `ANYCHD`, reproduces `TenYearCHD` for **all 4,240 patients with no disagreement**. The column therefore also counts people who died of something else or whose CHD follow-up ended early.

| Patients labelled 1 | Number |
|---|---|
| CHD event within ten years | 379 |
| No CHD; died within ten years (39 of them had a stroke) | 249 |
| No CHD; CHD follow-up ended within ten years (all known alive at ten years) | 16 |
| **Total** | **644** |

**Consequences**
- The column means "follow-up without CHD lasted less than ten years", which mixes CHD with death from other causes.
- The real ten-year CHD rate is 379 of 4,240 (8.9%), not 15.2%.
- Any published result that calls this column CHD risk has the same problem, including our earlier analyses.
- **The Gate 3 pilot remains a valid engineering check.** Its inner scores have no meaning for CHD.

*This finding assumes that the event fields in the CRAN copy are faithful. The exact rule with no exceptions makes an error there very unlikely. BioLINCC can confirm it.*

## 4. Data-quality questions from Gate 3, now answered

| Observation | Answer from the source |
|---|---|
| Cholesterol of 696 mg/dL | **Original data.** The documented range is 107 to 696, and the same patient has this value in the source. It should not be removed or corrected |
| Missing BMI: 10 of 19 patients labelled 1 | Only **2** had CHD. The other 8 died without CHD. The apparent link reflects the labelling error |
| 318 patients with high pressure but no hypertension label | Expected: the definition needs treatment or high readings at a *second* examination |
| Glucose | casual (not fasting) serum glucose |
| Hidden identifiers | none in our file. However, each row can be matched to a teaching-data record, because every predictor profile is unique |

## 5. Options

| Option | Publishable? | Main cost |
|---|---|---|
| **A. Framingham research data** (BioLINCC FHS-Cohort) | yes, under its agreement | full or expedited ethics approval (waivers are not accepted), an institutional account, waiting time; commercial-use limits |
| **B. Another cohort with clear research terms** | depends on the cohort | new search and design |
| **C. Continue with PTB-XL alone** | yes: CC BY 4.0 on PhysioNet (version 1.0.3). Use that original, not a Kaggle copy | narrower paper |
| D. This file with a corrected outcome | **not without written agreement from BioLINCC** | even then, altered values limit the conclusions |

**Recommended:** A for the clinical question, with C continuing meanwhile. Option A has one further advantage: the research data contain repeated examinations, so a *real* temporal model would become possible. This file cannot support one.

## 6. Citation and restrictions, if a source is approved

| Source | Requirement known so far |
|---|---|
| Teaching data | not for publication |
| FHS-Cohort | ethics approval and data agreement; acknowledgement wording to be taken from the agreement |
| Kaggle page | should not be cited as the original source |

## Sources

- [BioLINCC teaching data documentation](https://biolincc.nhlbi.nih.gov/media/teachingstudies/FHS_Teaching_Longitudinal_Data_Documentation_2021a.pdf)
- [BioLINCC teaching datasets](https://biolincc.nhlbi.nih.gov/teaching/)
- [BioLINCC FHS-Cohort](https://biolincc.nhlbi.nih.gov/studies/framcohort/)
- [Kaggle dataset](https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset)
- [PTB-XL on PhysioNet](https://physionet.org/content/ptb-xl/)
- [riskCommunicator on CRAN](https://cran.r-project.org/web/packages/riskCommunicator/index.html), [description of its 4,240-row subset](https://search.r-project.org/CRAN/refmans/riskCommunicator/html/cvdd.html)

Read on 23 December 2026.
